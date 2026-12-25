"""The sounds of the six strings and how much to trust them when placing notes."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..device import anywhere
from . import overtones as clips, stretch
from .tab import MAX_FRET

WEIGHTS = Path(__file__).parents[1] / "data" / "stringnet.pt"
WORST = -9.0
CLIPS = ("P", "M", "O", "near")
LOWEST, PITCHES = 36, 53  # of the pitches it knows
FRETS = 22                # the highest fret a string has
NO = -1e4                 # for a string that can't play the pitch
INPUTS = ("P", "M", "O", "near", "midi", "fret")  # as data.py keeps them


class StringNet(nn.Module):
    """`sound=False`: only the pitches and the tuning. What that gets right is habit, not hearing."""

    def __init__(self, sound=True, channels=48, hidden=256, drop=0.25):
        super().__init__()
        self.sound = sound
        if sound:
            def layer(a, b, stride):
                return [nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
            self.conv = nn.Sequential(*layer(9, channels, (1, 2)), *layer(channels, channels, (2, 1)),
                                      *layer(channels, 2 * channels, (1, 2)), nn.Conv2d(2 * channels, 16, 1), nn.ReLU())
            self.a = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(16 * 12 * 6, hidden), nn.ReLU())
            self.m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 48, 32), nn.ReLU())
        self.p = nn.Sequential(nn.Linear(PITCHES + 12 + 61, 64), nn.ReLU())
        self.o = nn.Sequential(nn.Dropout(drop), nn.Linear(64 + (hidden + 32 if sound else 0), 96), nn.ReLU(), nn.Linear(96, 6))

    def forward(self, picture, envelope, overlap, near, midi, fret):
        """`fret`: notes x 6, the fret this pitch has on each string (below 0: it is lower than the open string)"""
        can = (fret >= 0) & (fret <= FRETS)
        index = (midi - LOWEST).clamp(0, PITCHES - 1)
        pitch = torch.zeros(len(midi), PITCHES, device=midi.device).scatter_(1, index[:, None], 1.)
        x = self.p(torch.cat([pitch, fret.float().clamp(-12, 24) / 12, can.float(), near], 1))
        if self.sound:
            x = torch.cat([x, self.a(self.conv(torch.cat([picture, overlap[:, None]], 1))), self.m(envelope)], 1)
        return self.o(x).masked_fill(~can, NO)


def like(state):
    """An empty network of the size these weights were trained in, with the weights in it."""
    sound = "conv.0.weight" in state
    net = StringNet(sound, *((len(state["conv.0.weight"]), len(state["a.2.weight"])) if sound else ()))
    net.load_state_dict(state)
    return net


def batch(notes, rows, where="cpu"):
    x = [notes[k][rows.to(notes[k].device)].to(where) for k in INPUTS]
    return [a.float() if a.dtype == torch.float16 else a for a in x]


@torch.no_grad()
def says(net, notes, rows):
    """rows x 6: the logarithm of how likely the network finds each string."""
    where = next(net.parameters()).device
    return torch.cat([torch.log_softmax(net(*batch(notes, i, where)), 1).clamp(min=-12).cpu() for i in torch.as_tensor(rows).split(2048)]).numpy()


def logs(x):
    """Made to add up to one: rows x 6 logarithms."""
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def below(x, can):
    """How far each string is under the best one."""
    return np.where(can, np.maximum(x - np.where(can, x, -99).max(1, keepdims=True), WORST), WORST)


def in_reach(start, fret, said, can, seconds, width=2.0):
    """For each note and string, how well its fret goes with where the hand probably is for the notes around it."""
    out, likely, is_open = np.zeros((len(start), 6)), np.exp(said) * can, fret == 0
    first, last = np.searchsorted(start, start - seconds), np.searchsorted(start, start + seconds)
    for i in range(len(start)):
        around = np.r_[max(first[i], i - 24):i, i + 1:min(last[i], i + 25)]
        if len(around):
            far = (fret[around][None] - fret[i][:, None, None]) / width
            fits = (likely[around][None] * np.where(is_open[around][None], 0.6, np.exp(-far ** 2 / 2))).sum(2)
            near = np.exp(-np.abs(start[around] - start[i]) / seconds * 1.5)
            out[i] = (np.log(fits + 0.03) * near).sum(1) / near.sum()
    return np.where(is_open, 0, out - np.where(can, out, WORST).max(1, keepdims=True))


def views(d, answers, plain, pulled):
    """Features per string, features per note, and the mask of playable strings."""
    fret, start = d["pitch"][:, None] - d["opens"], d["start"]
    can = (fret >= 0) & (fret <= MAX_FRET)
    engine = logs(np.where(can, -d["engine"], -60))
    clear = (np.clip(d["rel"], 0.05, 1.5) * np.clip(d["rise"], 1, 10))[:, None]
    _, which, count = np.unique(d["pitch"], return_inverse=True, return_counts=True)

    def elsewhere(x):
        """the same of all notes of this pitch in the song, the clear ones counting most"""
        total, weight = np.zeros((len(count), 6)), np.zeros((len(count), 1))
        np.add.at(total, which, np.where(can, np.clip(x, WORST, 9), 0) * clear)
        np.add.at(weight, which, clear)
        return (total / weight)[which]

    each = [below(engine, can), in_reach(start, fret, engine, can, 1.5), fret / 12, (fret == 0) * 1.0, pulled["fits"], elsewhere(pulled["fits"])]
    of_note = [np.minimum(d["n"], 6) / 6, np.clip(d["rise"], -5, 20) / 10, np.clip(d["rel"], 0, 2), d["share"], np.full(len(fret), d["share"].mean()),
               np.sort(engine, 1)[:, -1], np.log1p(count[which]) / 5, pulled["sharp"]]
    together = 0
    for answer in answers:
        said = logs(np.where(can, answer, -60))
        heard = np.where(can, said - plain, 0)  # beyond habit
        each += [below(said, can), below(elsewhere(said), can), below(heard, can), below(elsewhere(heard), can)]
        together = together + said / len(answers)
    each += [in_reach(start, fret, together, can, 1.5), in_reach(start, fret, together, can, 6.0), in_reach(start, fret, logs(engine + 0.5 * together), can, 4.0)]
    return np.stack(each, 2).astype(np.float32), np.stack(of_note, 1).astype(np.float32), can


class Weigher(nn.Module):
    def __init__(self, each, about):
        super().__init__()
        self.plain, self.deep = nn.Linear(each, 1), nn.Sequential(nn.Linear(each + about, 48), nn.ReLU(), nn.Dropout(0.1),
                                                                        nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.plain.weight)
        self.plain.weight.data[0, 0] = 1  # it starts as the engine

    def forward(self, x, about, can):
        both = torch.cat([x, about[:, None].expand(-1, 6, -1)], 2)
        return (self.plain(x) + self.deep(both))[..., 0].masked_fill(~can, -1e4)


def pictures(sound, start, end, pitch, cache=None):
    """The sound near each note and how much the other pitches may cover it."""
    if cache is None:
        return _pictures(sound, start, end, pitch)
    # One entry per listener, even during sweeps over many note thresholds.
    # Changes to the extractor invalidate it even with identical inputs.
    import hashlib
    import tempfile
    digest = hashlib.sha256(Path(clips.__file__).read_bytes())
    digest.update(Path(__file__).read_bytes())
    for array in (sound, start, end, pitch):
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(np.ascontiguousarray(array))
    key = digest.hexdigest()
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if saved["key"].item() == key:
                return {k: saved[k] for k in saved.files if k != "key"}
    made = _pictures(sound, start, end, pitch)
    with tempfile.TemporaryDirectory(dir=cache.parent) as folder:
        tmp = Path(folder) / "pictures.npz"
        np.savez(tmp, key=key, **made)
        tmp.replace(cache)
    return made


def _pictures(sound, start, end, pitch):
    at, rise = clips.attacks(sound, start, pitch)
    made, out = clips.clips(sound, at, pitch), []
    for i, p in enumerate(pitch):
        now = np.minimum(end, min(max(end[i], start[i] + 0.05), start[i] + 0.15)) - np.maximum(start, start[i] - 0.03) > 0.03
        others = sorted({int(q) for q in pitch[now & (pitch != p)]})
        out.append((clips.overlap(p, others), clips.neighbours(p, others), len(others) + 1, clips.clear(made["strong"][i], p, others)))
    overlap, near, n, rel = (np.array(x) for x in zip(*out))
    return {"P": made["picture"], "M": made["envelope"], "O": overlap, "near": near, "n": n, "rise": rise, "rel": rel, "share": made["share"]}


def inputs(d):
    """Tensors shared by the listening networks and the one that knows only pitches."""
    x = {k: torch.from_numpy(d[k]) for k in CLIPS}
    x.update(midi=torch.from_numpy(d["pitch"]).long(), fret=torch.from_numpy(d["pitch"][:, None] - d["opens"]).long())
    return x


@lru_cache(maxsize=2)
def load(path):
    """The listeners of each kind, how to weigh their answers, and those that read the whole song with them (`reader.py`)."""
    from .reader import Reader
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    listeners = [[like(state).eval() for state in group] for group in bundle["listeners"]]
    weighers = []
    for state in bundle.get("weighers", ()):
        each = state["plain.weight"].shape[1]
        net = Weigher(each, state["deep.0.weight"].shape[1] - each)
        net.load_state_dict(state)
        weighers.append(net.eval())
    readers = []
    for one in bundle.get("readers", ()):
        net = Reader(**one["size"])
        net.load_state_dict({k: v.float() for k, v in one["state"].items()}, strict=False)  # some never learned whose a note is
        readers.append(net.eval())
    return listeners, weighers, bundle["usual"].numpy(), readers


def evidence(d, heard, plain):
    """Log likelihood ratio of the first listener against the one given only pitches."""
    fret = d["pitch"][:, None] - d["opens"]
    can = (fret >= 0) & (fret <= MAX_FRET)

    def playable(x):
        return logs(np.where(can, x, -60)).clip(-8, 0)
    return playable(heard) - playable(plain)


@torch.no_grad()
def costs(d, trained, share, extra=0., where="cpu"):
    """Blend the engine's costs with the evidence in a recording, before the final hand placement."""
    from . import reader
    listeners, weighers, usual, readers = trained
    for net in (*(net for group in listeners for net in group), *readers):
        net.to(where)
    x, rows = {k: v.to(where) for k, v in inputs(d).items()}, np.arange(len(d["pitch"]))
    plain, *answers = [logs(np.mean([says(net, x, rows) for net in group], 0)) for group in listeners]
    opinions = []
    if weighers:
        fits, sharp = stretch.fits(d, np.exp(answers[0]), usual)
        args = [torch.from_numpy(a) for a in views(d, answers, plain, dict(fits=fits, sharp=sharp))]
        said = np.mean([torch.log_softmax(net(*args), 1).numpy() for net in weighers], 0)
        opinions.append(np.maximum(said + (extra * evidence(d, answers[0], plain) if extra else 0), -30))
    if readers:
        song = reader.in_order(d, *reader.kinds(d, plain, answers, usual))
        opinions.append(np.mean([reader.says(net, song, where)[0] for net in readers], 0))
    said = np.mean(opinions, 0)
    return (1 - share) * np.minimum(d["engine"], 60) - share * np.maximum(said, -60)


def listen(notes, engine, guitar, recording, path, share=.5, extra=0., device=None, cache=None):
    """Use sounding pitches, including the capo. Keep the engine's row order and any notes outside the neck."""
    import soundfile as sf

    pitch = np.array([n["pitch"] for n in notes])
    fret = pitch[:, None] - guitar.open
    rows = np.flatnonzero(((fret >= 0) & (fret <= MAX_FRET)).any(1))
    if not len(rows) or not share:
        return engine
    start, end = (np.array([n[key] for n in notes]) for key in ("start", "end"))
    i = rows[np.lexsort((pitch[rows], start[rows]))]
    sound, rate = sf.read(recording, dtype="float32", always_2d=True)
    if rate != clips.RATE:
        raise ValueError(f"Expected {clips.RATE} Hz, got {rate}")
    d = pictures(sound.mean(1), start[i], end[i], pitch[i], cache)
    d.update(pitch=pitch[i], start=start[i], opens=np.asarray(guitar.open), engine=engine[i], conf=np.array([n.get("conf", 1.) for n in notes])[i])
    result = engine.copy()
    result[i] = anywhere(lambda where: costs(d, load(path), share, extra, where), device)
    return result
