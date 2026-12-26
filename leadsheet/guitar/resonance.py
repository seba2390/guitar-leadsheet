"""Estimate sounding open strings from pitch activity throughout the recording.

One vote per pitch per second. The four views are GuitarNet and Dettato on
the isolated guitar, then the same two on the less selective guitar stem.
Every candidate sees the same measurements, independently of note selection.
"""
import numpy as np

from . import tab, tuningnet
from .tuning import Guitar, STANDARD

VIEWS = (("alone_guitarnet", 100), ("alone_dettato", 50), ("guitarnet", 100), ("dettato_maps", 50))


def pool(source, rate):
    """Bucket frame probabilities into seconds, indexed by MIDI pitch."""
    x = source["frame"].astype(np.float32, copy=False)
    n = len(x) // rate
    peaks = x[:n * rate].reshape(n, rate, 88).max(axis=1)
    return np.pad(peaks, ((0, 0), (21, 19)))


def combine(views):
    n = min(map(len, views))
    return np.stack([v[:n] for v in views])


def alternatives():
    """Stacks of fourths and fifths, with a choice of top interval, or paired drones.

    Use a higher cost than common tunings. Unisons can count a pitch twice,
    so require especially strong support before proposing them.
    """
    seen = set(map(tuple, tuningnet.WAYS))
    for gap in (5, 7):
        for top in (3, 4, 5, 7):
            intervals = (0, gap, 12, 12 + gap, 24, 24 + top)
            # Major open C is already in the shorter list at some heights.
            major = gap == 7 and top == 4
            cost = 13 if major else 14 if gap == top else 16
            for low in range(34, 48):
                notes = tuple(low + i for i in intervals)
                if notes not in seen:
                    yield Guitar(notes, max(low - 36, 0)), cost
        for low in range(34, 48):
            for high in (12, gap, 12 - gap):
                notes = tuple(low + i for i in (0, gap, 12, 12, 12 + high, 12 + high))
                yield Guitar(notes, max(low - 38, 0)), 19


def named(guitar):
    # Prefer the conventional names Open E and Open A when those same
    # pitches could also be Open D or G with a capo on the second fret.
    bare = Guitar(guitar.open)
    return bare if bare.name in ("Open E", "Open A") else guitar


_EXTRA, _COST = zip(*alternatives())
GUITARS = tuple(named(tuningnet.guitar(i)) for i in range(len(tuningnet.WAYS))) + _EXTRA
WAYS = np.array([g.open for g in GUITARS])
PRIOR = np.r_[2 * tuningnet.USUAL, -np.array(_COST)]
LOW = WAYS[:, 0]
UNIFORM = (np.diff(WAYS) == np.diff(STANDARD)).all(1)
DROP = (np.diff(WAYS) == np.diff((38, *STANDARD[1:]))).all(1)
BEYOND_REACH = np.maximum(np.abs(WAYS[:, None] - WAYS[None]) - tab.REACH, 0).mean(2)


def activity(x):
    power = (x * x).sum(1)
    return power, power / np.maximum(power.sum(1, keepdims=True), 1e-6)


def clues(f, ways=WAYS):
    o = ways[:, 0]
    h = f[:, ways]
    cumulative = f.cumsum(1)
    under = cumulative[:, o - 1]
    near = under - cumulative[:, o - 6]
    low = h[:, :, 0]
    # The first string might never sound. Also try the second as the anchor.
    boundary = np.stack([np.log1p(100 * low), np.log1p(100 * under), np.log1p(100 * near),
                         np.sqrt(low), np.sqrt(under), np.log1p(100 * h[:, :, 1])], 2)
    total = h.sum(2)
    breadth = np.sqrt(h).sum(2)
    evidence = np.stack([total, breadth, h[:, :, :3].sum(2), (total - .4).clip(0), (breadth - 1.2).clip(0),
                         (np.sqrt(h[:, :, :3]).sum(2) - .5).clip(0)], 2)
    return np.concatenate([boundary, evidence], 2).transpose(1, 0, 2)


def evidence(x, weights):
    power, f = activity(x)
    votes = clues(f).reshape(len(WAYS), -1) @ weights
    # A match to several strings is stronger than a single loud note.
    g = f[1]
    breadth = np.sqrt(g[WAYS]).sum(1)
    ring = 12 * np.maximum(breadth - 1.2, 0)

    # Count low notes only when they persist, survive separation and have
    # either independent support or a bass doubling them an octave down.
    h = power[1]
    together = (x[1] * x[0]).sum(0)
    bass = np.pad(f[3, :-12], (12, 0))
    support = np.minimum(h / 60, 1) * np.minimum(h / max(1, len(x[1])) / .25, 1)
    support *= np.minimum((h + 1) / (power[3] + 1) / .75, 1)
    support *= np.maximum(together / 20, bass / .05).clip(0, 1)
    below = np.maximum.accumulate(np.where(np.arange(128) >= 33, support, 0))[LOW - 1]
    lowered = (UNIFORM | DROP) & (LOW < STANDARD[0])
    floor = lowered * (5 * support[LOW] - 2) - 7 * below

    # A lowered guitar should have a clearer floor than the competing
    # bass notes. A capo should explain more than an ordinary guitar.
    rival = np.maximum.accumulate(np.where(np.arange(128) >= 32, h, 0))[LOW - 1]
    conflict = np.minimum(rival / np.maximum(h[LOW], 1), 1)
    floor -= 4 * (UNIFORM & lowered) * conflict**2
    raised_drop = DROP & (LOW > 38)
    raised = (UNIFORM & (LOW > STANDARD[0])) | raised_drop
    advantage = np.log((.05 + g[WAYS].sum(1)) / (.05 + g[list(STANDARD)].sum()))
    advantage -= np.log1p(g.cumsum()[LOW - 1] / .02)
    capo = raised * advantage.clip(-2, 2) - 2 * raised_drop
    return PRIOR + votes + ring + floor + capo


def steady(values):
    """In a close call, avoid moving the hand far if another answer is right.

    A semitone of error on an open string moves its notes one fret. Charge
    only the part of that shift outside one hand position, averaged over
    strings and weighted by the support for each competing tuning.
    """
    support = np.exp(values - values.max(axis=-1, keepdims=True))
    support /= support.sum(axis=-1, keepdims=True)
    return values - support @ BEYOND_REACH


def scores(x, weights):
    return steady(evidence(x, weights))


def listen(alone, guitar, band, weights):
    views = [pool(source, rate) for source, (_, rate) in zip((*alone, guitar, band), VIEWS, strict=True)]
    return GUITARS[int(scores(combine(views), weights).argmax())]
