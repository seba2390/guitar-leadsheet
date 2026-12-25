"""Reads all notes of a song together with what the listeners heard of each (`stringnet.py`), and says the string.

Most wrong strings come in passages: the whole hand is put one string over. So this network, a transformer, looks at up to a thousand
notes at a time: their pitches and times, what was heard of each, of the same pitch in the whole song and of the same phrase wherever
it comes back. `python -m models.stringnet.reader` trains it."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fingering, stringnet, stretch
from .tuning import STANDARD as OPEN, Guitar

STANDARD = np.array(OPEN)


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
        self.last, self.string, self.own = nn.LayerNorm(wide), nn.Linear(wide, 6), nn.Linear(wide, 1)
        self.register_buffer("speed", 10000 ** (-torch.arange(0, wide // heads, 2) / (wide // heads)), persistent=False)

    def forward(self, pitch, place, count, plain, ear, can):
        """How likely each string is, and that the note is the guitarist's at all. `ear`: all noughts where nothing was heard"""
        x = self.pitch(pitch) + self.place(place) + self.count(count) + self.plain(plain) + self.ear(ear)
        angle = torch.arange(x.shape[1], device=x.device)[:, None] * self.speed
        cos, sin = angle.cos(), angle.sin()
        for layer in self.layers:
            x = layer(x, cos, sin)
        x = self.last(x)
        return self.string(x).float().masked_fill(~can, -1e4), self.own(x)[..., 0].float()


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


def kinds(d, plain, answers, usual):
    """What was heard, for `told`: (notes x 6 x kinds, notes x 5 or, with the notes' "conf", 6). `plain`: what the listener without
    ears says of each string, `answers`: what the others do."""
    fret = d["pitch"][:, None] - d["opens"]
    can = (fret >= 0) & (fret <= stringnet.FRETS)
    plain, *answers = [stringnet.logs(np.where(can, x, -60)) for x in (plain, *answers)]
    fits, sharp = stretch.fits(d, np.exp(answers[0]), usual)
    of_string = [np.where(can, fits, 0)]
    for said in answers:
        of_string += [np.where(can, (said - plain).clip(-8, 8) / 3, 0), stringnet.below(said, can) / 5]
    of_note = [np.clip(d["rel"], 0, 2), np.clip(d["rise"], -5, 20) / 10, d["share"], sharp, np.minimum(d["n"], 6) / 6]
    return np.stack(of_string, 2).astype(np.float32), np.stack(of_note + ([d["conf"]] if "conf" in d else []), 1).astype(np.float32)


def in_order(d, sound, about):
    """The notes in the order they are read; `order`: where each came from."""
    guitar = Guitar(tuple(int(p) for p in d["opens"]), 0)
    order = fingering.in_order(d["start"], d["pitch"])
    return dict(time=d["start"][order], pitch=(d["pitch"] - guitar.by)[order], sound=sound[order], about=about[order],
                off=np.subtract(guitar.strings, STANDARD), order=order)


@torch.no_grad()
def says(net, song, where="cpu", window=1024):
    """(notes x 6 logarithms, how likely each note is the guitarist's), in the order of the song's own rows"""
    of = [torch.from_numpy(np.asarray(song[k], None if k == "pitch" else np.float32)).to(where)[None] for k in ("time", "pitch", "sound", "about")]
    off = torch.from_numpy(song["off"]).to(where)[None]
    inputs = told(of[0], of[1], of[2], of[3], torch.ones_like(of[1], dtype=torch.bool), off)
    n = len(song["pitch"])
    total, own, seen = (torch.zeros(n, k, device=where) for k in (6, 1, 1))
    for a in range(0, max(n - window // 2, 1), window // 2):
        with torch.autocast(where, torch.bfloat16):
            string, whose = net(*(x[:, a:a + window] for x in inputs))
        total[a:a + window] += torch.log_softmax(string, 2)[0].clamp(min=-30)
        own[a:a + window] += torch.sigmoid(whose)[0, :, None]
        seen[a:a + window] += 1
    out, whose = np.empty((n, 6)), np.empty(n)
    out[song["order"]] = (total / seen).cpu().numpy()
    whose[song["order"]] = (own / seen)[:, 0].cpu().numpy()
    return out, whose
