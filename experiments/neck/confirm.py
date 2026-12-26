"""Reproduce the installed profiles independently and challenge their sensitivity."""
from collections import Counter

import numpy as np

from benchmark import catalog, run
from benchmark.admission.isolated import who
from leadsheet.guitar import resonance as ear, tuningnet as tn
from models.tuningnet.profiles import fit
from .cache import data
from .evidence import summary
from .relative import maps


def inputs():
    ms = maps()
    songs = catalog.lessons()
    train = catalog.train_songs()
    assert [s.id for s in train] == [s.id for s in songs[:len(train)]]
    x = np.stack([ear.clues(ear.activity(m["x"])[1]).reshape(len(ear.WAYS), -1) for m in ms])
    labels = {tuple(o): i for i, o in enumerate(tn.WAYS)}
    target = np.array([labels.get(tuple(m["truth"]), -1) for m in ms])
    fold = np.array([m["fold"] for m in ms])
    artist = np.unique([who(s.artist) for s in songs], return_inverse=True)[1]
    n = len(train)

    def crossed(groups, keep=True):
        predictions = np.zeros(x[:n].shape[:2])
        for k in np.unique(groups[:n]):
            use = (target >= 0) & (groups != k) & keep
            w = fit(x[use, :len(tn.WAYS)], target[use], np.ones(use.sum()))
            rows = groups[:n] == k
            predictions[rows] = x[:n][rows] @ w
        return predictions

    return train, ms[:n], fold, artist, crossed


def check():
    train, ms, folds, artist, crossed = inputs()
    ds = data()
    truth = np.stack([m["truth"] for m in ms])
    np.testing.assert_array_equal(truth, [d["truth"] for d in ds])
    installed = [tn.load(run.models(song)["tuning_ear"]) for song in train]
    zero = np.zeros_like(installed[0])
    fixed = np.stack([ear.evidence(m["x"], zero) for m in ms])

    def infer(edit):
        return np.stack([ear.scores(edit(m["x"]), w) for m, w in zip(ms, installed)])

    full = infer(lambda x: x)
    raw = fixed + crossed(folds)
    np.testing.assert_allclose(full, ear.steady(raw), atol=1e-5)
    for name, scores in [("without fit", fixed), ("one artist out", ear.steady(fixed + crossed(artist))),
                         ("original vocabulary", raw[:, :len(tn.WAYS)]), ("before reach", raw), ("full", full)]:
        summary(ds, name, scores, ear.WAYS[:scores.shape[1]], True)
    print("capo", sum(ear.GUITARS[r.argmax()].capo == d["capo"] for d, r in zip(ds, full)))
    # Repeat each half to equalise the absolute support thresholds.
    for i in [0, 1]:
        summary(ds, f"half {i}", infer(lambda x: np.tile(np.array_split(x, 2, 1)[i], (1, 2, 1))), ear.WAYS)
        summary(ds, f"alternate {i}", infer(lambda x: np.repeat(x[:, i::2], 2, axis=1)), ear.WAYS)
    rng = np.random.default_rng(42)
    trials = []
    for _ in range(20):
        keep = (rng.random(artist.max()+1) < .8)[artist]
        scores = ear.steady(fixed + crossed(folds, keep))
        trials.append((ear.WAYS[scores.argmax(1)] == truth).all(1).sum())
    print("80% artist subsamples", sorted(Counter(trials).items()))


if __name__ == "__main__":
    check()
