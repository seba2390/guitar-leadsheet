"""Reads a whole song's notes together with what the listeners heard of each, and says the string.

Our songs are too few to learn that from: a network learns them by heart. SynthTab has 34,000 guitars with every string
known, and no sound. So each of its notes borrows what the listeners heard of a real note of that pitch on that string: one
real song lends to a whole passage, from one place in it, so that its mistakes come together as they do in a recording.

python -m models.stringnet.reader before                       # how guitarists play, without any sound
python -m models.stringnet.reader NAME --runs RUN ... --fold K # then with the sounds of the other artists' songs
python -m models.stringnet.reader NAME --score                 # placed by the engine, against the tabs"""
import argparse
import pickle
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from leadsheet.guitar import fingering, stringnet
from . import data, stretch, train, whole

LENGTHS = {128: 128, 256: 96, 512: 48, 1024: 24}  # notes in a window: windows in a batch
STANDARD = np.array([40, 45, 50, 55, 59, 64])
TRIES = 5   # songs asked for a sound, before a note goes without


# ---- the network

def turn(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(self, wide, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.first, self.second = nn.LayerNorm(wide), nn.LayerNorm(wide)
        self.ask, self.give = nn.Linear(wide, 3 * wide), nn.Linear(wide, wide)
        self.think = nn.Sequential(nn.Linear(wide, 4 * wide), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * wide, wide))

    def forward(self, x, cos, sin):
        b, n, w = x.shape
        q, k, v = self.ask(self.first(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(turn(q, cos, sin).type_as(v), turn(k, cos, sin).type_as(v), v, dropout_p=self.drop if self.training else 0)
        x = x + self.give(y.transpose(1, 2).reshape(b, n, w))
        return x + self.think(self.second(x))


class Reader(nn.Module):
    def __init__(self, kinds, about=5, wide=384, layers=8, drop=0.1):
        """`kinds`: things heard of each string of a note; `about`: things heard of the note"""
        super().__init__()
        heads, each = wide // 64, 18 * kinds + about + 1
        self.size = dict(kinds=kinds, about=about, wide=wide, layers=layers)
        self.pitch, self.place, self.count = nn.Embedding(64, wide), nn.Embedding(6, wide), nn.Embedding(7, wide)
        self.plain = nn.Linear(4 + 12, wide)
        self.ear = nn.Sequential(nn.Linear(each, wide), nn.GELU(), nn.Linear(wide, wide))
        self.layers = nn.ModuleList(Layer(wide, heads, drop) for _ in range(layers))
        self.last, self.string = nn.LayerNorm(wide), nn.Linear(wide, 6)
        self.register_buffer("speed", 10000 ** (-torch.arange(0, wide // heads, 2) / (wide // heads)), persistent=False)

    def forward(self, pitch, place, count, plain, ear, can):
        """`ear`: all noughts where nothing was heard"""
        x = self.pitch(pitch) + self.place(place) + self.count(count) + self.plain(plain) + self.ear(ear)
        angle = torch.arange(x.shape[1], device=x.device)[:, None] * self.speed
        cos, sin = angle.cos(), angle.sin()
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.string(self.last(x)).float().masked_fill(~can, -1e4)


# ---- what it is told

def mean_over(key, x, weight):
    """batch x notes x ...: for each note the mean of `x` over the notes of its window with the same `key`"""
    b, n, k = x.shape
    _, which = torch.unique(key + torch.arange(b, device=key.device)[:, None] * (key.max() + 1), return_inverse=True)
    which = which.flatten()
    total = torch.zeros(int(which.max()) + 1, k, device=x.device).index_add_(0, which, (x * weight).flatten(0, 1))
    much = torch.full((len(total), 1), 1e-3, device=x.device).index_add_(0, which, weight.flatten(0, 1))
    return (total / much)[which].view(b, n, k)


def told(time, pitch, sound, about, there, standard):
    """Of windows of notes in order: time, pitch (as on a guitar in standard tuning), what was heard of the strings (x 6 x kinds),
    how clear and whether anything was. `standard`: how far each string is from that (x 6)."""
    b, n = pitch.shape
    gap = torch.diff(time, dim=1, prepend=time[:, :1]).clamp(0, 3)
    new = gap > fingering.TOGETHER
    new[:, 0] = True
    at = torch.arange(n, device=time.device).expand(b, n)
    first = torch.where(new, at, 0).cummax(1).values
    stroke = new.cumsum(1) - 1 + at[:, :1] + torch.arange(b, device=time.device)[:, None] * n
    count = torch.bincount(stroke.flatten(), minlength=b * n)[stroke]
    step = torch.diff(pitch.float(), dim=1, prepend=pitch[:, :1].float()) / 12
    after = torch.cat((gap[:, 1:], gap[:, :1] * 0), 1)
    fret = pitch[..., None] - torch.as_tensor(STANDARD, device=pitch.device) - standard[:, None]
    can = (fret >= 0) & (fret <= stringnet.FRETS)
    plain = torch.cat((torch.stack((torch.log1p(gap * 10), torch.log1p(after * 10), step, (gap == 0).float()), -1),
                       (fret.clamp(-12, 24) / 12).float(), standard[:, None].expand(b, n, 6).float()), -1)
    # what was heard of the note, of its pitch in the whole song, and of the same five notes in a row
    sound = (sound * can[..., None] * there[..., None, None]).flatten(2)
    clear = (about[..., :1].clamp(0.05, 1.5) * about[..., 1:2].clamp(0.1, 1)) * there[..., None]
    p = F.pad(pitch, (2, 2), value=0)
    phrase = sum(p[:, k:n + k] * 97 ** k for k in range(5))
    ear = torch.cat((sound, mean_over(pitch, sound, clear), mean_over(phrase, sound, clear), about * there[..., None], there[..., None]), -1)
    return (pitch - 30).clamp(0, 63), (at - first).clamp(max=5), count.clamp(max=6), plain, ear, can


# ---- the real songs

def heard(song, runs, habit="habit"):
    """(time, pitch, string, sound x 6 x kinds, clearness, strings off standard, semitones the guitar is moved), in the order it is read;
    `order`: where each came from"""
    from leadsheet.guitar.tuning import Guitar
    d = whole.read(song, "notes")
    guitar = Guitar(tuple(int(p) for p in d["opens"]), 0)
    can = d["pitch"][:, None] >= d["opens"]
    can &= d["pitch"][:, None] <= d["opens"] + stringnet.FRETS
    plain = stringnet.logs(np.where(can, np.load(whole.FOLDER / f"{song}.{habit}.npy"), -60))
    pulled = whole.read(song, f"{runs[0]}.stretch")
    kinds = [np.where(can, pulled["fits"], 0)]
    for run in runs:
        said = stringnet.logs(np.where(can, np.load(whole.FOLDER / f"{song}.{run}.npy"), -60))
        kinds += [np.where(can, (said - plain).clip(-8, 8) / 3, 0), stringnet.below(said, can) / 5]
    about = np.stack([np.clip(d["rel"], 0, 2), np.clip(d["rise"], -5, 20) / 10, d["share"], pulled["sharp"], np.minimum(d["n"], 6) / 6], 1)
    order = fingering.in_order(d["start"], d["pitch"])
    return dict(time=d["start"][order], pitch=(d["pitch"] - guitar.by)[order], string=d["string"][order], sound=np.stack(kinds, 2)[order].astype(np.float32),
                about=about[order].astype(np.float32), off=np.subtract(guitar.strings, STANDARD), order=order)


TOGETHER = 16  # practice songs that lend as one: each has only a hundred clear notes


def practice(runs, where="cuda"):
    """What was heard of the clear notes of the practice songs (band.py), as lending songs, each with the `fold` of the artist
    behind it. The listeners never heard that artist, nor any practice song."""
    path = whole.FOLDER / f"band.{'.'.join(runs)}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    with np.load(data.FOLDER / "band.npz") as f:
        d = {k: f[k] for k in f.files}
    d["opens"] = d.pop("tuning")
    fret = d["pitch"][:, None] - d["opens"]
    can, x = (fret >= 0) & (fret <= stringnet.FRETS), stringnet.inputs(d)
    answers = {run: np.zeros((len(fret), 6)) for run in ("habit", *runs)}
    for run, out in answers.items():
        for k in range(data.FOLDS):
            rows = np.flatnonzero(d["back_fold"] == k)
            net = stringnet.like(torch.load(train.RUNS / run / f"fold{k}.pt", map_location="cpu")).to(where).eval()
            out[rows] = stringnet.says(net, x, rows)
        out[:] = stringnet.logs(np.where(can, out, -60))
    with np.load(stretch.USUAL) as f:
        usual = f["usual"]
    songs = {}
    order = np.argsort(d["song"], kind="stable")
    for rows in np.split(order, np.flatnonzero(np.diff(d["song"][order])) + 1):
        one = {k: d[k][rows] for k in ("P", "O", "pitch", "opens")}
        fits, sharp = stretch.fits(one, np.exp(answers[runs[0]][rows]), usual)
        kinds = [np.where(can[rows], fits, 0)]
        for run in runs:
            said = answers[run][rows]
            kinds += [np.where(can[rows], (said - answers["habit"][rows]).clip(-8, 8) / 3, 0), stringnet.below(said, can[rows]) / 5]
        about = np.stack([np.clip(d["rel"][rows], 0, 2), np.clip(d["rise"][rows], -5, 20) / 10, d["share"][rows], sharp, np.minimum(d["n"][rows], 6) / 6], 1)
        if (one["opens"] == STANDARD).all():
            songs.setdefault((str(d["kind"][rows[0]]), int(d["back_fold"][rows[0]])), []).append(
                dict(pitch=one["pitch"], string=d["string"][rows], sound=np.stack(kinds, 2).astype(np.float32), about=about.astype(np.float32)))
    out = []
    for (_, k), some in songs.items():
        for i in range(0, len(some), TOGETHER):
            out.append(dict({w: np.concatenate([s[w] for s in some[i:i + TOGETHER]]) for w in ("pitch", "string", "sound", "about")}, fold=k, off=np.zeros(6, int)))
    path.write_bytes(pickle.dumps(out))
    return out


class Lenders:
    """What was heard of the real notes, to be borrowed by (song, string, pitch)."""

    def __init__(self, songs, where, blur=0., jitter=0.08):
        self.blur, self.jitter = blur, jitter
        songs = [s for s in songs if not s["off"].any()]
        key = np.concatenate([(i * 7 + s["string"]) * 128 + s["pitch"] for i, s in enumerate(songs)])
        order = np.argsort(key, kind="stable")  # of one key: as they come in the song
        self.count = torch.from_numpy(np.bincount(key, minlength=len(songs) * 7 * 128)).to(where)
        self.first = self.count.cumsum(0) - self.count
        self.songs = len(songs)
        self.sound, self.about = (torch.from_numpy(np.concatenate([s[k] for s in songs])[order]).to(where) for k in ("sound", "about"))
        self.many = torch.tensor([len(s["pitch"]) ** 0.5 for s in songs], device=where)

    def lend(self, string, pitch):
        b, n = pitch.shape
        where = pitch.device
        which = torch.zeros_like(pitch)
        there = torch.zeros(b, n, dtype=torch.bool, device=where)
        part = torch.arange(n, device=where) // int(torch.randint(48, 200, ()))  # a passage has one place in the real song
        for _ in range(TRIES):
            song = torch.multinomial(self.many, b, replacement=True)[:, None]
            key = (song * 7 + string.long()) * 128 + pitch.long()
            many = self.count[key]
            at = torch.rand(b, int(part[-1]) + 1, device=where)[:, part] + self.jitter * torch.randn(b, n, device=where)
            row = self.first[key] + (at.remainder(1) * many).long().clamp(max=(many - 1).clamp(min=0))
            new = ~there & (many > 0)
            which = torch.where(new, row, which)
            there |= new
        sound, about = self.sound[which], self.about[which]
        if self.blur:
            # no note may be learned by heart: what was heard is stretched, shaken and partly left out
            sound = sound * torch.exp(self.blur * torch.randn(b, 1, 1, sound.shape[-1], device=where)) + self.blur * torch.randn_like(sound)
            sound = sound * (torch.rand(b, 1, 1, sound.shape[-1], device=where) > 0.15)
            about = about + self.blur * torch.randn_like(about)
        return sound, about, there


class Tabs:
    def __init__(self, where):
        with np.load(data.FOLDER / "synthtab.npz") as f:
            self.time, self.pitch, self.string, at = (torch.from_numpy(f[k]) for k in ("t", "pitch", "string", "at"))
        self.time, self.pitch, self.string = (x.to(where) for x in (self.time, self.pitch, self.string))
        self.at, self.where = torch.cat((at, torch.tensor([len(self.pitch)]))).unique(), where
        self.long = torch.diff(self.at)

    def windows(self, n, b):
        fits = torch.where(self.long >= n, self.long.clamp(max=3000).float(), 0.)
        which = torch.multinomial(fits, b, replacement=True)
        start = self.at[which] + (torch.rand(b) * (self.long[which] - n + 1)).long()
        rows = (start[:, None] + torch.arange(n)).to(self.where, non_blocking=True)
        return self.time[rows], self.pitch[rows].long(), self.string[rows].long()


def from_tabs(tabs, lenders, size, where="cuda"):
    """Batches of SynthTab's guitars. Up to a tenth of the notes are false. Without lenders there is no sound."""
    wrong = torch.tensor([-12, 12, 7, -5, 3, -2, 2, 5], device=where)

    def draw(n, b):
        time, pitch, string = tabs.windows(n, b)
        false = torch.rand(b, n, device=where) < torch.rand(b, 1, device=where) * 0.1
        pitch = torch.where(false, (pitch + wrong[torch.randint(8, (b, n), device=where)]).clamp(40, 86), pitch)
        if lenders:
            sound, about, there = lenders.lend(string, pitch)
            there &= torch.rand(b, 1, device=where) > 0.1  # some windows without any sound
        else:
            sound, about = torch.zeros(b, n, 6, size["kinds"], device=where), torch.zeros(b, n, size["about"], device=where)
            there = torch.zeros(b, n, dtype=torch.bool, device=where)
        return time, pitch, torch.where(false, -100, string), sound, about, there, torch.zeros(b, 6, dtype=torch.long, device=where)
    return draw


def from_ours(songs, where="cuda"):
    """The same of our own songs, with their own sounds."""
    def draw(n, b):
        long = [s for s in songs if len(s["pitch"]) >= n] or songs
        n = min(n, *(len(s["pitch"]) for s in long))
        chosen = [long[i] for i in torch.randint(len(long), (max(b // 4, 4),))]
        start = [int(torch.randint(len(s["pitch"]) - n + 1, ())) for s in chosen]
        time, pitch, string, sound, about = (torch.from_numpy(np.stack([s[k][a:a + n] for s, a in zip(chosen, start)])).to(where)
                                             for k in ("time", "pitch", "string", "sound", "about"))
        there, off = torch.ones_like(pitch, dtype=torch.bool), torch.from_numpy(np.stack([s["off"] for s in chosen])).to(where)
        return time, pitch, torch.where(string < 0, -100, string), sound, about, there, off
    return draw


def learn(net, draws, steps, pace, seed=0, where="cuda", say="", look=None):
    """`draws`: where batches come from, in turn. A string below 0 teaches nothing."""
    torch.manual_seed(seed)
    net.train()
    fast = torch.compile(net) if where == "cuda" else net
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=0.02, fused=where == "cuda")
    slope = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps, pct_start=0.1)
    began, sizes, total = time.time(), list(LENGTHS), 0.
    for step in range(steps):
        n = sizes[int(torch.randint(len(sizes), ()))]
        when, pitch, string, sound, about, there, off = draws[step % len(draws)](n, LENGTHS[n])
        with torch.autocast(where, torch.bfloat16):
            said = fast(*told(when.float(), pitch, sound, about, there, off))
        possible = said.gather(2, string.clamp(min=0)[..., None])[..., 0] > -9e3
        loss = F.cross_entropy(said.flatten(0, 1), torch.where(possible, string, -100).flatten(), ignore_index=-100)
        best.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        slope.step()
        total += loss.detach()
        if (step + 1) % 500 == 0:
            print(f"{say}{step + 1} steps, loss {float(total) / 500:.4f}, {time.time() - began:.0f} s", flush=True)
            total = 0.
            if look and step + 1 < steps:
                net.eval()
                look(f"after {step + 1} steps")
                net.train()
    return net.eval()


@torch.no_grad()
def says(net, song, where="cuda", window=1024):
    """notes x 6 logarithms, in the order of the song's own rows"""
    of = [torch.from_numpy(np.asarray(song[k])).to(where)[None] for k in ("time", "pitch", "sound", "about")]
    off = torch.from_numpy(song["off"]).to(where)[None]
    inputs = told(of[0].float(), of[1], of[2], of[3], torch.ones_like(of[1], dtype=torch.bool), off)
    n = len(song["pitch"])
    total, seen = torch.zeros(n, 6, device=where), torch.zeros(n, 1, device=where)
    for a in range(0, max(n - window // 2, 1), window // 2):
        with torch.autocast(where, torch.bfloat16):
            total[a:a + window] += torch.log_softmax(net(*(x[:, a:a + window] for x in inputs)), 2)[0].clamp(min=-30)
        seen[a:a + window] += 1
    out = np.empty((n, 6))
    out[song["order"]] = (total / seen).cpu().numpy()
    return out


def score(name, also, jobs):
    """Placed by the engine, alone and together with what else is known."""
    from multiprocessing import get_context
    with open(whole.FOLDER / f"{name}.weighed.pkl", "rb") as f:
        said = pickle.load(f)
    if also:
        with open(whole.FOLDER / f"{also}.weighed.pkl", "rb") as f:
            other = pickle.load(f)
        said = {s: (x + np.maximum(other[s], -30)) / 2 for s, x in said.items()}
    with get_context("spawn").Pool(jobs) as pool:
        whole.report(name + (f" and {also}" if also else ""), said, pool)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name")
    ask.add_argument("--runs", nargs="+", default=["fast48", "even"])
    ask.add_argument("--fold", type=int)
    ask.add_argument("--before", default="before", help="the run that knows how guitarists play")
    ask.add_argument("--steps", type=int, default=6000)
    ask.add_argument("--pace", type=float, default=3e-4)
    ask.add_argument("--own", type=int, default=0, help="steps after that with our own songs too")
    ask.add_argument("--size", type=int, nargs=2, default=[384, 8], metavar=("WIDE", "LAYERS"))
    ask.add_argument("--blur", type=float, default=0.)
    ask.add_argument("--jitter", type=float, default=0.08)
    ask.add_argument("--practice", action="store_true", help="the practice songs lend their sounds too")
    ask.add_argument("--look", action="store_true", help="test it every 500 steps")
    ask.add_argument("--score", action="store_true")
    ask.add_argument("--also", help="score it together with these weighed answers")
    ask.add_argument("--jobs", type=int, default=30)
    a = ask.parse_args()
    if a.score:
        return score(a.name, a.also, a.jobs)
    torch.set_float32_matmul_precision("high")
    folder = train.RUNS / a.name
    folder.mkdir(parents=True, exist_ok=True)
    tabs, net = Tabs("cuda"), Reader(1 + 2 * len(a.runs), wide=a.size[0], layers=a.size[1]).cuda()
    if a.fold is None:
        learn(net, [from_tabs(tabs, None, net.size)], a.steps, a.pace)
        return torch.save(dict(size=net.size, state=net.state_dict()), folder / "net.pt")
    net.load_state_dict(torch.load(train.RUNS / a.before / "net.pt")["state"])
    artists = whole.known()
    songs = {s: heard(s, a.runs) for s in artists}
    seen, rest = ([s for s in songs if (data.fold(artists[s]) != a.fold) == other] for other in (True, False))
    lending = [songs[s] for s in seen] + [s for s in (practice(a.runs) if a.practice else ()) if s["fold"] != a.fold]
    lenders = Lenders(lending, "cuda", a.blur, a.jitter)

    def right(when):
        got = {s: says(net, songs[s]) for s in rest}
        true = {s: whole.read(s, "notes")["string"] for s in rest}
        print(f"fold {a.fold} {when}: {100 * np.mean([(got[s].argmax(1) == true[s]).mean() for s in rest]):.2f}% right before the placing, {len(rest)} songs", flush=True)
        return got

    right("without having learned to hear")
    learn(net, [from_tabs(tabs, lenders, net.size)], a.steps, a.pace, seed=a.fold + 1, say=f"fold {a.fold}: ", look=right if a.look else None)
    got = right("from the tabs")
    with open(whole.FOLDER / f"{a.name}.tabs.fold{a.fold}.pkl", "wb") as f:
        pickle.dump(got, f)
    if a.own:
        learn(net, [from_tabs(tabs, lenders, net.size), from_ours([songs[s] for s in seen])], a.own, a.pace / 3, seed=a.fold + 11, say=f"fold {a.fold}, ours: ")
        got = right("from our songs too")
    with open(whole.FOLDER / f"{a.name}.fold{a.fold}.pkl", "wb") as f:
        pickle.dump(got, f)
    torch.save(dict(size=net.size, state={k: v.half() for k, v in net.state_dict().items()}), folder / f"fold{a.fold}.pt")


if __name__ == "__main__":
    main()
