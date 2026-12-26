"""The shape the guitarist holds in each chord.

A small network, trained on tabs lined up with their recordings, says for every chord and every pitch
how likely the main guitar holds it there: from how long and how clearly it sounds, what sounds an
octave or a twelfth below it, the chord's name, and what happens wherever else the song has this chord
or one that sounds like it. The shape is then the one, of all that a hand can hold, that is expected to
share the most pitches with the guitarist's, on the strings where the notes were placed.
`python -m models.voicing.train` trains the network, on the train songs only.
"""
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from .. import DATA
from ..device import anywhere
from ..harmony import chords
from . import shapenet, shapes
from .tuning import STANDARD

WEIGHTS = DATA / "voicing.pt"
LOW, HIGH = 36, 84           # the pitches looked at: C2 to B5, as low as a string is ever tuned
PITCHES = np.arange(LOW, HIGH)
TWINS = 4                    # how many chords that sound most alike are asked too
SURE = 0.02, 0.98            # the least and the most that a pitch's chance may be
AGREE = 0.5                  # what the pitches count against the shape itself
SONG = 3.0                   # and what counts how well a shape does wherever the song has the chord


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
            if fret is not None and 0 <= at + fret < size[1]:
                first[i, at + fret] = 1.0
            if frets is not None:
                under = max(-at, 0)  # frets of a string tuned very low, whose notes are below LOW
                p = frets[i][k][1 + under:size[1] - at + 1]
                on_string[i, at + under:at + under + len(p)] = np.maximum(on_string[i, at + under:at + under + len(p)], p)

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


def playable(strings):
    """Playable shapes in this tuning. Two strings in unison explain only one pitch."""
    frets, pitches = shapes.library(strings)
    on = frets >= 0
    holes = 6 - on.argmax(1) - on[:, ::-1].argmax(1) - on.sum(1)
    low = np.where(frets > 0, frets, 99).min(1)
    low[low == 99] = 0
    stretch = np.maximum(0, frets.max(1) - low - 2)
    keep = (holes <= 1) & ((low <= 3) | (stretch == 0))
    frets, pitches = frets[keep], pitches[keep]
    mask = np.zeros((len(frets), len(PITCHES)), np.float32)
    i, j = np.where((pitches >= LOW) & (pitches < HIGH))
    mask[i, pitches[i, j] - LOW] = 1
    distinct = mask.sum(1)
    prior = (.12 * (frets == 0).sum(1) - .18 * holes[keep] - .025 * low[keep] - .08 * stretch[keep]
             - .15 * (on[keep].sum(1) - distinct))
    use = distinct >= 3
    return frets[use], mask[use], prior[use].astype(np.float32)


def _alternate(p, strings):
    """Maximize expected pitch overlap, with a small preference for easier grips."""
    frets, mask, prior = playable(strings)
    count = mask.sum(1)
    best = []
    for start in range(0, len(p), 16):
        heard = p[start:start + 16].astype(np.float32)
        shared = heard @ mask.T
        overlap = shared / (heard.sum(1, keepdims=True) + count - shared)
        best.extend(frets[(overlap + .1 * prior).argmax(1)])
    return best


def choose(segs, notes, faint, guitar, frets=None, net=None, shape_net=None, agree=AGREE, strings=STANDARD):
    """The shape of each chord: six frets, None where muted. `notes`: on their strings; `faint`: every note heard."""
    if not segs or not notes:
        return []
    p = chances(*clues(segs, notes, guitar, frets, strings), net or load())
    if tuple(strings) != STANDARD:
        return [[int(f) if f >= 0 else None for f in row] for row in _alternate(p, strings)]
    p = np.clip(p, *SURE)
    rows = lambda notes, *keys: np.array([[n[k] for k in keys] for n in notes], float)
    seen = shapenet.clues(
        rows(segs, "start", "end"), np.array([s["root"] for s in segs]), np.array([_quality(s) for s in segs]),
        rows(faint, "start", "end", "pitch", "conf"), rows(notes, "start", "end", "string", "fret"), strings)
    held, chance = shapenet.likely(seen, shape_net) if shape_net else anywhere(
        lambda device: shapenet.likely(seen, shapenet.load(device=device)))
    at = np.clip(held + np.array(strings) - LOW, 0, len(PITCHES) - 1)
    odds = np.log(p / (1 - p))[np.arange(len(segs))[:, None, None], at]
    score = chance + agree * np.where(held >= 0, odds, 0).sum(2)
    score[(held >= 0).sum(2) < 3] = -np.inf
    score += SONG * np.log(_through_the_song(segs, held, score) + 0.02)
    best = held[np.arange(len(segs)), score.argmax(1)]
    return [[int(f) if f >= 0 else None for f in row] for row in best]


def _through_the_song(segs, held, score):
    """How much each chord's shapes are favoured by all the chords of the same name together, 0 to 1:
    guitarists keep to one shape for a chord."""
    share = np.exp(score - score.max(1, keepdims=True))
    share *= np.array([min(s["end"] - s["start"], 8.0) for s in segs])[:, None] / share.sum(1, keepdims=True)
    names, votes = [(s["root"], s["quality"]) for s in segs], defaultdict(Counter)
    for name, shapes, much in zip(names, held.tolist(), share):
        for shape, m in zip(shapes, much):
            votes[name][tuple(shape)] += m
    return np.array([[votes[name][tuple(shape)] for shape in shapes] for name, shapes in zip(names, held.tolist())]) \
        / np.array([sum(votes[name].values()) for name in names])[:, None]


def _quality(seg):
    return chords.QNAMES.index(seg["quality"]) if seg["quality"] in chords.QNAMES else 0
