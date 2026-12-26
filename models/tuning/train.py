"""Train the app's tuning finder (leadsheet/guitar/tuningfinder.py): on SynthTab's guitars, then on the train songs.

    python -m models.tuning.train            five-fold check, by artist: how often is the tuning right?
    python -m models.tuning.train --save     learn from all of them and write leadsheet/data/tuning.npz
    python -m models.tuning.train --net      first learn anew, from SynthTab, how guitars in each tuning look

The network learns from SynthTab alone. There are no open tunings in there, so half of the guitars are written anew
as a player in DADGAD, open D, open G or double drop D would play the same chords (`Player`). Every guitar is moved
up or down at random, so that no pitch is more common in itself. Our own songs teach whose the low notes are, and how
much the network, the lowest notes and the sort of song count: too little to overfit on. Run it after benchmark.run has
heard the songs and models.notes has made its five models; validation and test songs are never opened. `--net` needs
models.common.synthtab and a graphics card, and takes about ten minutes.
"""
import argparse
import multiprocessing
from multiprocessing.pool import ThreadPool

import numpy as np

from benchmark import catalog, score, tabs
from leadsheet.guitar import tuning, tuningfinder as finder
from leadsheet.guitar.tuning import STANDARD
from ..common import synthtab
from ..common.folds import FOLDS, fold, held_artist

OPENS = [g.open for _, _, g in finder.GUITARS]
STEPS = np.array(list(finder.KINDS.values()))
# --- practice
VIEWS, MOMENTS = 4, 800                # how often each guitar of SynthTab is heard, and for how many moments
SHOWN = (.4, .16, .12, .12, .12, .08)  # how often the network is shown each of finder.KINDS
ANEW = (.2, .1, .2, .2, .2, .1)        # ... and how often a guitar is written anew for it
HOME = (None, None, 2, 2, 7, 2)        # the key each open tuning is made for
TRIADS = ((0, 4, 7), (0, 3, 7), (0, 7))
# --- the network
WIDTH, DROP, DECAY = 224, 0.2, 0.1
BATCH, ROUNDS, PACE = 256, 4000, 2e-3
# --- what counts how much: how it starts, and how strongly it is held there
SAYS, HELD = 0.7, {"says": 4, "strings": 2, "group": 1, "song": 20}


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that never learned from this artist."""
    return data / f"tuning-fold{fold(artist)}.npz"


# ---- our own songs

def look(song, held_artist=None):
    """What the engine hears in a song: {"fold", "part", "opens": what the tab's strings sound, "heard": rows of start, end,
    pitch, chance, "own", "anyone": which of them the main guitar, and any track, plays, "loud": finder.loudness};
    None if its tab has no guitar with six strings."""
    from benchmark import run
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or not main.notes or len(main.tuning) != 6:
        return None
    seen, real = [], finder.find
    finder.find = lambda notes, low=None, *_: seen.append((notes, low)) or tuning.Guitar()
    try:
        run.analyze(song.id, {"key": "rules", "tuning_ear": "off", "second": "off", "hand_model": "none", "voicing": "library",
                              "note_model": str(run.unseen(held_artist or song.artist)["note_model"]), "tempo_choice": "off",
                              "chord_names": "rules", "fretnet": "off"})
    finally:
        finder.find = real
    (notes, low), marks, when = seen[0], [], run.heard_when(song.id, fit)
    if tab.spans is not None:  # another guitar plays the rest
        notes = [n for n, ok in zip(notes, run.taught(tab, when, [n["start"] for n in notes])) if ok]
    if len(notes) < finder.FEW:
        return None
    index = {id(n): i for i, n in enumerate(notes)}
    for of in (main.notes, [n for t in tab.tracks if any(t.tuning) for n in t.notes]):
        hit = np.zeros(len(notes), bool)
        hit[[index[id(n)] for _, n in score.match(when, of, notes)]] = True
        marks.append(hit)
    rows = finder.table(notes)
    return {"fold": fold(song.artist), "part": song.part, "opens": score.opens(main), "heard": rows, "own": marks[0],
            "anyone": marks[1], "loud": finder.loudness(rows, low).astype(np.float32)}


# ---- SynthTab's guitars, some of them in tunings it doesn't have

def shapes(steps, keep=6, extra=()):
    """For each root and major, minor and fifth: ({the pitches of a shape, -1 where a string is silent}, how likely each
    is) of the shapes that lie best in a tuning, or None. Down the neck, and further up with open strings left to ring.
    `steps`: how far each string is from standard tuning; `extra`: tones the tuning's chords have besides."""
    opens, down = np.add(STANDARD, steps), np.arange(-1, 5)
    every = lambda frets: np.stack(np.meshgrid(*[frets] * 6, indexing="ij"), -1).reshape(-1, 6)
    grips = [g[(g >= 0).sum(1) >= 4] for g in [every(down)]]
    for n in range(5, 13):
        g = every(np.array([-1, 0, n, n + 1, n + 2]))
        grips.append(g[((g >= 0).sum(1) >= 4) & ((g >= n).sum(1) >= 2)])
    g = np.concatenate(grips)
    held = np.where(g > 0, g, 99)
    fingers, barred = (g > 0).sum(1), (g == held.min(1)[:, None]).sum(1)
    g = g[np.where(barred >= 2, fingers - barred + 1, fingers) <= 4]
    inside = (g < 0) & (np.cumsum(g >= 0, 1) > 0) & (np.cumsum((g >= 0)[:, ::-1], 1)[:, ::-1] > 0)
    g = g[inside.sum(1) <= 1]
    pitches = np.where(g >= 0, opens + g, -1)
    bass = pitches[np.arange(len(g)), (g >= 0).argmax(1)]
    height = np.where(g > 0, g, 0).sum(1) / np.maximum((g > 0).sum(1), 1)
    out = {}
    for root in range(12):
        step = np.where(pitches >= 0, (pitches - root) % 12, -1)
        for q, triad in enumerate(TRIADS):
            k = np.flatnonzero(np.isin(step, (-1, *triad, *extra)).all(1))
            third = (step[k] == triad[1]).any(1) if q < 2 else 1
            added = ((step[k] >= 0) & ~np.isin(step[k], triad)).sum(1)
            good = ((g[k] == 0).sum(1) + 0.6 * (g[k] >= 0).sum(1) + 2.0 * (bass[k] % 12 == root) - 0.32 * height[k]
                    + 0.8 * third - 0.7 * added + 0.6 * (step[k] == 0).any(1))
            best = np.argsort(-good)[:keep]
            odds = np.exp(good[best] - good[best[:1]])
            out[root, q] = (pitches[k[best]], odds / odds.sum()) if len(k) else None
    return out


def chords_of(notes):
    """(which two seconds each note is in, the root and TRIADS that fit each two seconds best)."""
    part, step = ((notes[:, 0] - notes[0, 0]) / 2).astype(int), np.arange(12)
    heard = np.zeros((part.max() + 1, 12))
    np.add.at(heard, (part, notes[:, 2].astype(int) % 12), np.minimum(notes[:, 3], 2) + 0.1)
    heard /= np.maximum(heard.max(1, keepdims=True), 1e-6)
    fits = np.stack([heard @ (np.isin((step - step[:, None]) % 12, t) * 1.8 - 0.8).T for t in TRIADS], 2)
    fits[:, :, 2] += 0.3
    return (part, *divmod(fits.reshape(len(heard), -1).argmax(1), 3))


class Player:
    """Plays a song in another tuning: the same rhythm on the same strings, with the chords as they lie there."""

    def __init__(self, steps=STEPS, home=HOME, anew=ANEW):
        self.steps, self.home, self.anew = steps, home, anew
        self.shapes = [shapes(s, extra=(2, 5) if tuple(s) == finder.KINDS["DADGAD"] else ()) for s in steps]

    def __call__(self, rng, notes, kind):
        """(the notes, by how many semitones the song moved to suit the tuning)."""
        part, root, triad = chords_of(notes)
        count = np.bincount(root[part], minlength=12)
        key = int(np.argmax(count + 0.5 * np.roll(count, -7) + 0.4 * np.roll(count, -5)))
        if self.home[kind] is None:
            by = int(rng.integers(-5, 7))
        else:
            by = (self.home[kind] + (0 if rng.random() < 0.7 else int(rng.choice([5, 7, 2, 10, 9]))) - key + 5) % 12 - 5
        _, at, together = np.unique(np.round(notes[:, 0], 2), return_inverse=True, return_counts=True)
        lowest, melody, hand, out = STANDARD[0] + self.steps[kind][0], rng.random() * 0.5, {}, notes.copy()
        for i, k in enumerate(part):
            chord, string, pitch = (int(root[k] + by) % 12, int(triad[k])), int(notes[i, 1]), notes[i, 2] + by
            if chord not in hand or rng.random() < 0.002:
                known = self.shapes[kind][chord]
                hand[chord] = None if known is None else known[0][rng.choice(len(known[1]), p=known[1])]
            shape = hand[chord]
            if shape is not None and (together[at[i]] > 1 or rng.random() > melody):
                if shape[string] < 0:
                    sounding = np.flatnonzero(shape >= 0)
                    string = int(sounding[np.argmin(abs(sounding - string))])
                pitch = shape[string]
            out[i, 1:3] = string, max(pitch, lowest)
        return out[np.unique(out[:, :2], axis=0, return_index=True)[1]], by


def as_heard(rng, song, k, start, end, sure):
    """Rows of start, end, pitch, chance, string (-1: not this guitar's note): guitar `k` of `song` between two times, as the engine hears a guitar in a band.
    For every note of its own there are about one and a half of the others' and three that nobody played.
    `sure`: confidence samples for the guitarist's, the others' and the wrong notes."""
    guitars, basses = song[1], song[2]
    notes, by, _ = guitars[k]
    during = lambda rows: rows[(rows[:, 0] >= start) & (rows[:, 0] < end)][:, :4]
    some = lambda rows, missing: rows[rng.random(len(rows)) >= missing]
    missing = np.clip(rng.uniform(0.01, 0.2) + rng.normal(0, 0.08, 128), 0, 0.9)
    own = during(notes)
    own = some(own, missing[own[:, 2].astype(int).clip(0, 127)])
    if len(own) < 30:
        return None
    rest, n = [], len(own)
    for j, (theirs, moved, _) in enumerate(guitars):
        if j != k and rng.random() < 0.8:
            rest.append(some(during(theirs), rng.uniform(0.05, 0.6)) + (0, 0, moved - by, 0))
    rest += [some(during(theirs), rng.uniform(0.05, 0.6)) + (0, 0, -by, 0) for theirs in basses[:2]]
    for _ in range(rng.integers(0, 4)):  # singers, keys, strings: tones of what is played, in a register of their own
        m = int(n * rng.uniform(0.05, 0.7))
        of, middle = own[rng.integers(n, size=m)], rng.uniform(50, 76)
        step = (of[:, 2] + (rng.random(m) < 0.35) * rng.choice([2, -2, 5, -3, 1], m)) % 12
        rest.append(np.c_[of[:, 0] + rng.uniform(-0.3, 0.6, m), np.full(m, -1),
                          step + 12 * np.round((middle + rng.normal(0, 4, m) - step) / 12), of[:, 3] * rng.uniform(0.3, 2, m)])
    others = np.concatenate([np.zeros((0, 4)), *rest])
    real, m = np.concatenate([own, others]), int(n * np.exp(rng.uniform(0, np.log(10))))
    wrong, kind = real[rng.integers(len(real), size=m)].copy(), rng.random(m)
    again, overtone, odd = kind < 0.35, (kind >= 0.35) & (kind < 0.75), kind >= 0.75
    wrong[again, 0] += rng.random(again.sum()) * wrong[again, 3] + 0.08
    wrong[overtone, 0] += rng.normal(0, 0.04, overtone.sum())
    wrong[overtone, 2] += rng.choice([12, 12, 12, 19, 24, 28, -12, -12, 31, 7, -5], overtone.sum())
    wrong[odd, 0] += rng.normal(0, 0.5, odd.sum())
    wrong[odd, 2] += rng.choice([-2, 2, 1, -1, 3, -3, 5, -7, 7, 4, 0], odd.sum())
    wrong[:, 3] *= rng.uniform(0.1, 1, m)
    out = []
    for who, (rows, chance) in enumerate(zip((own, others, wrong), sure[rng.integers(len(sure))])):
        chance = np.sort(rng.choice(chance, len(rows)))  # long notes are surer
        rank = np.argsort(np.argsort(rows[:, 3] + rng.normal(0, 1.5, len(rows)) * (rows[:, 3].std() if len(rows) else 0)))
        out.append(np.c_[rows[:, 0] + rng.normal(0, 0.015, len(rows)), rows[:, 0] + rows[:, 3] * rng.uniform(0.4, 1.1, len(rows)),
                         rows[:, 2], chance[rank], rows[:, 1] if who == 0 else np.full(len(rows), -1)])
    return np.concatenate(out)


def practice(job):
    """[(which of finder.KINDS, rows as `as_heard` gives them)] of a song of SynthTab, as if none was moved."""
    seed, song, sure, player = job
    rng, out = np.random.default_rng(seed), []
    for k, (notes, _, strings) in enumerate(song[1]):
        for view in range(VIEWS):
            start = notes[0, 0] + rng.random() * 0.7 * max(notes[-1, 0] - notes[0, 0] - 60, 0)
            end, kind, heard = start + 1.3 * MOMENTS * finder.STEP, int(strings[0] == STANDARD[0] - 2), song
            own = notes[(notes[:, 0] >= start) & (notes[:, 0] < end)]
            if len(own) < 30:
                continue
            if view % 2:
                kind = int(rng.choice(len(player.anew), p=player.anew))
                own, moved = player(rng, own, kind)
                guitars = [(own if j == k else n + np.array([0, 0, moved, 0], np.float32), b, s) for j, (n, b, s) in enumerate(song[1])]
                basses = [np.c_[b[:, :2], b[:, 2] + moved + 12 * (b[:, 2] + moved < 26), b[:, 3:]] for b in song[2]]
                heard = (song[0], guitars, basses)
            rows = as_heard(rng, heard, k, start, end, sure)
            if rows is not None:
                out.append((kind, (rows - (start, start, 0, 0, 0)).astype(np.float32)))
    return out


# ---- the network

def build():
    """finder.looks, to learn with. Takes a batch of finder.picture."""
    import torch
    from torch import nn
    F, places, reach, together = nn.functional, finder.PLACES, finder.REACH, finder.TOGETHER

    class Block(nn.Module):
        def __init__(self, far):
            super().__init__()
            self.far, self.d = far, nn.Dropout(DROP)
            self.n, self.t, self.m = nn.LayerNorm(WIDTH), nn.Linear(3 * WIDTH, WIDTH), nn.LayerNorm(WIDTH)
            self.a, self.b = nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(3 * WIDTH, WIDTH)

        def forward(self, x):
            y, k = self.n(x), self.far
            x = x + self.d(F.gelu(self.t(torch.cat((F.pad(y, (0, 0, k, 0))[:, :-k], y, F.pad(y, (0, 0, 0, k))[:, k:]), -1))))
            return x + self.d(self.b(F.gelu(self.a(self.m(x)))))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.i, self.i2 = nn.Linear(4 * reach * together, WIDTH), nn.Linear(4 * reach, WIDTH)
            self.net, self.att = nn.Sequential(*[Block(k) for k in (1, 2, 4, 8)]), nn.Linear(WIDTH, 1)
            self.o = nn.Sequential(nn.LayerNorm(3 * WIDTH), nn.Dropout(0.2), nn.Linear(3 * WIDTH, WIDTH), nn.GELU(),
                                   nn.Dropout(0.2), nn.Linear(WIDTH, len(STEPS)))

        def forward(self, x):
            many, n, low = len(x), x.shape[3] // together, STANDARD[0] + finder.LOWEST - finder.UNDER - finder.BOTTOM
            x = x[:, :, low:low + places + reach - 1]
            often = x.mean(3).sqrt().unfold(2, reach, 1)
            x = x.view(many, 4, -1, n, together).unfold(2, reach, 1)
            whole = self.i2(often.permute(0, 2, 1, 3).reshape(many * places, 1, -1))
            z = self.net(self.i(x.permute(0, 2, 3, 1, 4, 5).reshape(many * places, n, -1)) + whole)
            quiet = (x.sum((1, 4, 5)) == 0).reshape(many * places, -1)
            weigh = torch.softmax(self.att(z)[..., 0].float().masked_fill(quiet, -1e4), -1)[..., None]
            out = self.o(torch.cat((z.mean(1), (z * weigh).sum(1), whole[:, 0]), -1)).float()
            return out.view(many, places, -1).transpose(1, 2).flatten(1)

    return Net()


def pictures(torch, notes, which, by):
    """finder.picture of a batch, on the graphics card. `which`: the picture of each note; `by`: how far each is moved."""
    many, tall, n, device = len(by), finder.PITCHES, MOMENTS, notes.device
    a, b = (notes[:, 0] / finder.STEP).long(), (notes[:, 1] / finder.STEP).ceil().long()
    p = notes[:, 2].long() - finder.BOTTOM + by[which]
    k = (a >= 0) & (notes[:, 0] >= 0) & (a < n) & (p >= 0) & (p < tall)
    a, b, at, sure = a[k], b[k].clamp(max=n), which[k] * tall + p[k], notes[k, 3]
    b = torch.maximum(b, a + 1)
    starts = torch.zeros(many * tall * n, device=device).scatter_reduce_(0, at * n + a, sure, "amax").view(many, tall, n)
    sounds = torch.zeros(many * tall * (n + 1), device=device)
    sounds.index_add_(0, at * (n + 1) + a, sure)
    sounds.index_add_(0, at * (n + 1) + b, -sure)
    sounds = sounds.view(many, tall, n + 1).cumsum(2)[..., :n].clamp(0, 1)
    return torch.stack((starts, (starts > finder.SURE).float(), sounds, (sounds > finder.SURE).float()), 1)


def batch(torch, notes, at, kinds, pick):
    """A batch with every guitar moved, played faster or slower and cut short at random, and the places in finder.GUITARS."""
    many, device = len(pick), notes.device
    some = lambda *shape: torch.rand(many, *shape, device=device)
    long = at[pick + 1] - at[pick]
    which = torch.repeat_interleave(torch.arange(many, device=device), long)
    rows = notes[at[pick][which] + torch.arange(len(which), device=device) - (long.cumsum(0) - long)[which]].clone()
    never = some(128) < 0.12 * some(1)
    whole = MOMENTS * finder.STEP
    start = some() * whole / 2
    end = start + whole * (0.25 + 0.75 * some())
    keep = (torch.rand(len(rows), device=device) < (0.35 + 0.65 * some())[which]) & ~never[which, rows[:, 2].long().clamp(0, 127)]
    keep &= (rows[:, 0] >= start[which]) & (rows[:, 0] < end[which])
    rows, which = rows[keep], which[keep]
    rows[:, 3] = (rows[:, 3] * (0.7 + 0.6 * some())[which] + 0.08 * torch.randn(len(rows), device=device)).clamp(0.01, 1)
    rows[:, :2] = (rows[:, :2] - 12 * some()[which, None]) * (0.8 + 0.45 * some())[which, None]
    by = torch.randint(finder.LOWEST, finder.HIGHEST + 1, (many,), device=device)
    # a capo moves the guitar and not the bass: what would then lie an octave above a bass's lowest notes is played there
    rows[:, 2] -= 12 * ((rows[:, 2] >= STANDARD[0] - by.clamp_min(0)[which]) & (rows[:, 2] < STANDARD[0]) & (some() < 0.7)[which])
    return pictures(torch, rows, which, by), by - finder.LOWEST + finder.PLACES * kinds[pick]


def learn_looks(jobs, seed=0):
    """The network's arrays, independent of all benchmark recordings."""
    import torch
    sure, player = synthtab.confidences(), Player()
    with multiprocessing.Pool(jobs) as pool:
        made = [item for group in pool.imap(practice, ((i, s, sure, player) for i, s in enumerate(synthtab.songs())), chunksize=20)
                for item in group]
    print(f"{len(made)} guitars to practise on", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    kinds = torch.tensor([k for k, _ in made], device=device)
    notes, at = torch.tensor(np.concatenate([r for _, r in made]), device=device), torch.tensor(np.cumsum([0] + [len(r) for _, r in made]), device=device)
    odds = (torch.tensor(SHOWN, device=device) / torch.bincount(kinds, minlength=len(SHOWN)))[kinds]
    net = build().to(device)
    fast, best = torch.compile(net), torch.optim.AdamW(net.parameters(), PACE, weight_decay=DECAY)
    speed = torch.optim.lr_scheduler.OneCycleLR(best, PACE, total_steps=ROUNDS, pct_start=0.1)
    for k in range(ROUNDS):
        x, want = batch(torch, notes, at, kinds, torch.multinomial(odds, BATCH, True))
        with torch.autocast(device, torch.bfloat16):
            says = fast(x)
        loss = torch.nn.functional.cross_entropy(says, want, label_smoothing=0.02)
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
        best.step()
        speed.step()
        if k % 500 == 499:
            print(f"round {k + 1}: {loss.item():.2f}", flush=True)
    return arrays(net)


def arrays(net):
    return {**{k: v.detach().cpu().numpy().astype(np.float16) for k, v in net.state_dict().items()}, "shown": np.float32(SHOWN)}


# ---- what counts how much

def learn_whose(songs):
    """finder.whose's numbers: how the loudness of a low note's partials tells whether the main guitar plays it."""
    from scipy.optimize import minimize
    x = np.concatenate([s["signs"] for s in songs])
    own = np.concatenate([s["own"][finder.among(s["heard"])] for s in songs]).astype(float)
    count = np.concatenate([np.full(len(s["signs"]), 1 / np.sqrt(len(s["signs"]) + 20)) for s in songs])
    count /= count.sum()
    net = {"whose.middle": x.mean(0), "whose.spread": x.std(0) + 1e-6}
    x = finder.told(x, net)

    def wrong(w):
        says, free = x @ w, np.r_[0, w[1:]]
        off = 1 / (1 + np.exp(-says)) - own
        return count @ (np.logaddexp(0, says) - own * says) + 1e-3 * free @ free, x.T @ (count * off) + 2e-3 * free

    net["whose"] = minimize(wrong, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x
    return {k: np.float32(v) for k, v in net.items()}


def learn_mix(songs):
    """finder.weigh's numbers, from songs with "says", "strings", "song", "opens" and "part". Songs that are "tuned" were
    picked for a rare tuning: they say which rare tuning looks like what, but not how often one is rare."""
    from scipy.optimize import minimize
    songs = [s for s in songs if s["opens"] in OPENS]
    says, strings, song = (np.array([s[k] for s in songs]) for k in ("says", "strings", "song"))
    right, me = np.array([OPENS.index(s["opens"]) for s in songs]), np.arange(len(songs))
    fixed = {"middle": np.median(song, 0), "spread": song.std(0) + 1e-6}
    size = {"says": (), "strings": (strings.shape[1],), "group": (finder.GROUPS.shape[1],), "song": (song.shape[1], finder.GROUPS.shape[1])}
    ends = np.cumsum([0] + [int(np.prod(v)) for v in size.values()])
    split = lambda w: {**fixed, **{k: w[a:b].reshape(v) for (k, v), a, b in zip(size.items(), ends, ends[1:])}}
    start = np.r_[SAYS, np.zeros(ends[-1] - 1)]
    held = np.concatenate([np.full(int(np.prod(v)), float(HELD[k])) for k, v in size.items()])
    usual = np.log(finder.USUAL)
    ruled_out = np.array([s.get("part") == "tuned" for s in songs])[:, None] & (finder.GROUPS[:, 3:].sum(1) == 0)
    style = ((song - fixed["middle"]) / fixed["spread"]).clip(-3, 3)

    def wrong(w):
        mix = split(w)
        s = np.where(ruled_out, -1e9, mix["says"] * says + usual + np.einsum("b,nbk->nk", mix["strings"], strings)
                     + (mix["group"] + style @ mix["song"]) @ finder.GROUPS.T)  # finder.weigh, of all songs at once
        s -= np.logaddexp.reduce(s, 1)[:, None]
        off = np.exp(s)
        off[me, right] -= 1
        group = off @ finder.GROUPS
        slope = np.r_[(off * says).sum(), np.einsum("nk,nbk->b", off, strings), group.sum(0), (style.T @ group).ravel()]
        return -s[me, right].sum() + 0.5 * (held * (w - start) ** 2).sum(), slope + held * (w - start)

    return {k: np.float32(v) for k, v in split(minimize(wrong, start, jac=True, method="L-BFGS-B").x).items()}


def tell(songs, got):
    """How often the tuning was right, all in all and by kind."""
    kinds = {}
    for s, g in zip(songs, got):
        steps = np.subtract(s["opens"], STANDARD)
        alike = len(set(steps[1:])) == 1
        kind = "drop" if alike and steps[0] == steps[1] - 2 else "open" if len(set(steps)) > 1 else "standard" if steps[0] == 0 else "capo" if steps[0] > 0 else "lower"
        kinds.setdefault(kind, []).append(g == s["opens"])
    every = [x for v in kinds.values() for x in v]
    return f"{100 * np.mean(every):.1f}% (" + ", ".join(f"{k} {sum(v)} of {len(v)}" for k, v in sorted(kinds.items())) + ")"


def main():
    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--net", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    known = [s for s in catalog.lessons() if (run.folder(s.id) / "timing.npz").exists()]
    if args.net:
        net = learn_looks(args.jobs, args.seed)
    else:
        with np.load(finder.WEIGHTS) as z:
            net = {k: z[k] for k in z.files}
    ready = {k: np.asarray(v, np.float32) for k, v in net.items()}
    spawn = multiprocessing.get_context("spawn")
    scored, got = [], []
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool, ThreadPool(args.jobs) as workers:
        for k in [*range(FOLDS), *([None] if args.save else [])]:
            # Fix the upstream model for the entire outer fold, not just the scored songs.
            artist = held_artist(known, k)
            rows = pool.starmap(look, [(s, artist) for s in known], chunksize=1)
            songs = [s for s in rows if s]
            for s in songs:
                s.update(signs=finder.signs(s["heard"], s["loud"]), strings=finder.strings_heard(*finder.lowest(s["heard"], s["loud"])),
                         song=finder.sort_of_song(s["heard"]))
            train = [s for s in songs if s["fold"] != k]
            whose = [learn_whose([s for s in train if s["fold"] != j]) for j in range(FOLDS)]
            says = workers.map(lambda s: finder.looks(finder.whose(s["heard"], s["loud"], whose[s["fold"]]), ready), songs)
            for s, x in zip(songs, says):
                s["says"] = x
            mix = learn_mix(train)
            if k is None:
                np.savez_compressed(finder.WEIGHTS, **{**net, **learn_whose(train), **mix})
                catalog.keep_learned("tuning_model", [s for s, row in zip(known, rows) if row])
                print("wrote", finder.WEIGHTS)
            else:
                np.savez_compressed(catalog.DATA / f"tuning-fold{k}.npz", **{**net, **whose[k], **mix})
                for s in songs:
                    if s["fold"] == k:
                        scored.append(s)
                        got.append(OPENS[int(finder.weigh(s["says"], s["strings"], s["song"], mix).argmax())])
    print(f"{len(scored)} songs, artists not learned from: tuning right {tell(scored, got)}")
    print(f"always standard: {100 * np.mean([s['opens'] == STANDARD for s in scored]):.1f}%")


if __name__ == "__main__":
    main()
