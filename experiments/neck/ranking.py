"""Whole-song pitch profiles, train-only controls and sampling stability."""
from collections import Counter

import numpy as np

from benchmark import catalog
from leadsheet.guitar import tuningnet as tn
from . import profiles
from .cache import data
from .evidence import summary
from .relative import maps


def support(x, ways=tn.WAYS, octave=True):
    ag, ad, _, gd = x
    power = (x*x).sum(1)
    f = power / np.maximum(power.sum(1, keepdims=True), 1e-6)
    breadth = np.maximum(0, (np.sqrt(f[1, ways]).sum(1)-1.2)*12)
    # Evidence that a pitch both persists and survives removing the bass.
    h = power[1]
    strength = np.minimum(h/60, 1)*np.minimum(h/max(1, len(ad))/.25, 1)
    retention = np.minimum((h+1)/(power[3]+1)/.75, 1)
    other = np.roll(f[3], 12)/.05 if octave else f[3]/.08
    heard = np.maximum((ad*ag).sum(0)/20, other).clip(0, 1)
    s = strength*retention*heard
    low = ways[:, 0]
    below = np.maximum.accumulate(s[33:48])[(low-34).clip(0, 14)]*(low > 33)
    # Standard or drop intervals, regardless of shift.
    closed = np.any((np.diff(ways)[:, None] == np.diff(tn.WAYS[[0,13]])).all(2), axis=1)
    return breadth, below, closed*(low < 40)*(s[low]*5-2)


def rank(ms, ds):
    x = np.stack([profiles.clues(d['x']).ravel().reshape(len(tn.WAYS), -1) for d in ms])
    n = len(ds)
    np.testing.assert_array_equal([d["truth"] for d in ds], [d["truth"] for d in ms[:n]])
    prior = tn.USUAL
    weight = np.ones(len(ms))
    y = profiles.crossed(ms, x, weight)[:n]
    broad, below, bonus = np.stack([support(d['x']) for d in ms[:n]], 1)
    extra = prior + broad - 7*below + bonus
    for name, scores in [
            ("whole only", profiles.crossed(ms, x, np.arange(len(ms)) < n)[:n]),
            ("all lessons", y), ("prior", y+prior), ("breadth", y+prior+broad),
            ("floor", y+prior+broad-7*below), ("complete", y+extra)]:
        summary(ds, name, scores, details=True)
        print("capo", sum(tn.guitar(int(r.argmax())).capo == d["capo"] for r, d in zip(scores, ds)))
    rng = np.random.default_rng(42)
    trials = []
    artists = [s.artist for s in catalog.lessons()]
    unique, ix = np.unique(artists, return_inverse=True)
    for _ in range(20):
        w = (rng.random(len(unique)) < .8)[ix]
        scores = profiles.crossed(ms, x, w)[:n] + extra
        trials.append(sum((tn.WAYS[r.argmax()] == d['truth']).all() for d, r in zip(ds, scores)))
    print("counts with 80% of training artists", sorted(Counter(trials).items()))
    return y+extra


if __name__ == "__main__":
    rank(maps(), data())
