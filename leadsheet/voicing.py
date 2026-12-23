"""The shape the guitarist holds in each chord.

A small network, trained on tabs lined up with their recordings, says for every chord and every pitch
how likely the main guitar holds it there: from how long and how clearly it sounds, what sounds an
octave or a twelfth below it, the chord's name, and what happens wherever else the song has this chord
or one that sounds like it. The shape is then the one, of all that a hand can hold, that is expected to
share the most pitches with the guitarist's, on the strings where the notes were placed.
`python -m benchmark.train_voicing` trains the network, on the tuning songs only.
"""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import chords, shapes
from .tuning import STANDARD

WEIGHTS = Path(__file__).with_name("data") / "voicing.pt"
LOW, HIGH = 36, 84           # the pitches looked at: C2 to B5, as low as a string is ever tuned
PITCHES = np.arange(LOW, HIGH)
TWINS = 4                    # how many chords that sound most alike are asked too
PLACED, HABIT = 1.0, 0.1     # what the strings of the placed notes and an easy grip count against the pitches


def _cover(segs, notes):
    """(chords x pitches: the share of the time each pitch sounds, how often it starts)."""
    share, starts = np.zeros((len(segs), len(PITCHES))), np.zeros((len(segs), len(PITCHES)))
    a, b, p = (np.array([n[k] for n in notes]) for k in ("start", "end", "pitch"))
    for i, s in enumerate(segs):
        both = np.minimum(b, s["end"]) - np.maximum(a, s["start"])
        k = np.flatnonzero((both > 0.03) & (p >= LOW) & (p < HIGH))
        np.add.at(share[i], p[k] - LOW, both[k] / (s["end"] - s["start"]))
        k = k[a[k] >= s["start"] - 0.05]
        np.add.at(starts[i], p[k] - LOW, 1.0)
    return np.minimum(share, 1.0), starts


def _elsewhere(x, keys, long):
    """What the other chords with the same key show, on average, and how many there are."""
    out, count, places = np.zeros_like(x), np.zeros(len(x)), defaultdict(list)
    for i, k in enumerate(keys):
        places[k].append(i)
    for at in places.values():
        total = (x[at] * long[at, None]).sum(0)
        for i in at if len(at) > 1 else ():
            out[i] = (total - x[i] * long[i]) / max(long[at].sum() - long[i], 1e-6)
            count[i] = len(at) - 1
    return out, count


def _twins(share, heard):
    """The chords that sound most like each one, and how much each of them counts."""
    x = np.sqrt(share) + np.sqrt(heard)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    alike = x @ x.T
    np.fill_diagonal(alike, 0.0)
    who = np.argsort(-alike, axis=1)[:, :TWINS]
    w = np.maximum(np.take_along_axis(alike, who, 1), 0) ** 4
    return who, w / np.maximum(w.sum(1, keepdims=True), 1e-6)


def _moved(x, by):
    """What `x` says of the pitch `by` semitones away."""
    return np.pad(x, ((0, 0), (24, 24)))[:, 24 + by:24 + by + x.shape[1]]


def clues(segs, notes, guitar, frets=None, strings=STANDARD):
    """(chords x pitches x clues, which pitches are worth asking about). `segs`: the chords, each with a
    first shape; `guitar`: guitarnet's probabilities; `frets`: chords x 6 x classes, fretnet.shape_probs;
    `strings`: what the open ones sound."""
    size = (len(segs), len(PITCHES))
    share, starts = _cover(segs, notes)
    heard = np.zeros((3, *size))
    for i, s in enumerate(segs):
        a, b = np.searchsorted(guitar["times"], [s["start"], s["end"]])
        part = slice(a, max(b, a + 1)), slice(LOW - 21, HIGH - 21)
        if len(guitar["note"][part]):
            note = guitar["note"][part]
            heard[:, i] = note.mean(0), np.percentile(note, 75, axis=0), guitar["onset"][part].max(0)
    mean = heard[0]
    first, on_string = np.zeros(size), np.zeros(size)
    for i, s in enumerate(segs):
        for k, fret in enumerate(s["shape"]):
            at = strings[k] - LOW
            if fret is not None and at + fret < size[1]:
                first[i, at + fret] = 1.0
            if frets is not None:
                p = frets[i][k][1:size[1] - at + 1]
                on_string[i, at:at + len(p)] = np.maximum(on_string[i, at:at + len(p)], p)

    root = np.array([s["root"] for s in segs])
    step = (PITCHES[None] - root[:, None]) % 12
    member = np.array([[bool(s["quality"] in chords.QNAMES and chords.MASK[chords.QNAMES.index(s["quality"]), k])
                        for k in range(12)] for s in segs])
    long = np.minimum([s["end"] - s["start"] for s in segs], 8.0)
    named = [(s["root"], s["quality"]) for s in segs]
    share_named, places = _elsewhere(share, named, long)
    who, w = _twins(share, mean)
    twins = lambda x: (x[who] * w[..., None]).sum(1)

    rel = share / np.maximum(share.max(1, keepdims=True), 1e-6)
    strong = rel > 0.15
    below = np.cumsum(strong, 1) - strong
    lowest = np.where(strong.any(1), strong.argmax(1), 0)
    chord = lambda x: np.repeat(np.asarray(x, float)[:, None], size[1], 1)  # one number for the whole chord
    parts = [(PITCHES - 60)[None].repeat(size[0], 0) / 12, np.take_along_axis(member, step, 1), first,
             share, np.log1p(starts), rel, *heard, on_string,
             share_named, _elsewhere(mean, named, long)[0], _elsewhere(share, list(root), long)[0],
             _elsewhere(first, named, long)[0], twins(share), np.log1p(twins(starts)),
             np.repeat((share * long[:, None]).sum(0)[None] / long.sum(), size[0], 0),
             *(_moved(rel, k) for k in (-12, 12, -19, -24)), *(_moved(mean, k) for k in (-12, 12, -19)),
             below / 3, (strong.sum(1, keepdims=True) - below - strong) / 3, (np.arange(size[1]) - lowest[:, None]) / 12,
             rel.argsort(1)[:, ::-1].argsort(1) / size[1], chord(np.log(long)), chord(np.log1p(places)),
             chord(strong.sum(1) / 6), chord(share.sum(1) / 6)]
    x = np.concatenate([np.stack(parts, -1), np.eye(12)[step]], -1).astype(np.float32)
    return x, (mean > 0.02) | (share > 0) | (share_named > 0.03)


def build(inputs, hidden=64):
    from torch import nn
    return nn.Sequential(nn.BatchNorm1d(inputs), nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, 1))


@lru_cache(maxsize=6)
def load(path=WEIGHTS):
    import torch
    state = {k: v.float() if v.is_floating_point() else v
             for k, v in torch.load(path, map_location="cpu", weights_only=True).items()}
    net = build(len(state["0.weight"]))
    net.load_state_dict(state)
    return net.eval()


def chances(x, ask, net):
    """How likely each pitch is held in each chord."""
    import torch
    out = np.zeros(ask.shape)
    if ask.any():
        with torch.no_grad():
            out[ask] = torch.sigmoid(net(torch.from_numpy(x[ask]))[:, 0]).numpy()
    return out


def best_shape(chance, seg, notes, placed=PLACED, habit=HABIT, strings=STANDARD):
    """The index in shapes.fingerings() of the shape that fits: `chance` of each pitch, `notes` on strings."""
    pitch, where = np.zeros((6, 21)), np.zeros((6, 21))  # by string and fret + 1; 0 is muted
    for k, low in enumerate(strings):
        p = chance[low - LOW:low - LOW + 20]
        pitch[k, 1:len(p) + 1] = p
    for n in notes:
        both = min(n["end"], seg["end"]) - max(n["start"], seg["start"])
        if both > 0.03 and n["fret"] < 20:
            where[n["string"], n["fret"] + 1] += both
    low, high, i, j = shapes._halves()
    add = lambda t: (t[0][low[0]] + t[1][low[1]] + t[2][low[2]])[i] + (t[3][high[0]] + t[4][high[1]] + t[5][high[2]])[j]
    hit = add(pitch)
    sounding = (shapes.fingerings() >= 0).sum(1)
    overlap = hit / (sounding + chance.sum() - hit)  # about the share of pitches in common
    return int((overlap + placed * add(where / max(where.sum(), 1e-6)) + habit * shapes.shape_tables(strings)[3]).argmax())


def choose(segs, notes, guitar, frets=None, net=None, placed=PLACED, habit=HABIT, strings=STANDARD):
    """The shape of each chord, as an index in shapes.fingerings(). `notes`: on their strings."""
    if not segs or not notes:
        return []
    p = chances(*clues(segs, notes, guitar, frets, strings), net or load())
    return [best_shape(p[i], s, notes, placed, habit, strings) for i, s in enumerate(segs)]
