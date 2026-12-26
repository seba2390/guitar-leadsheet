"""Ranking by fixed front ends. No artist-trained predictions as inputs."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import torch

from benchmark import catalog
from benchmark.admission.isolated import who
from models.common.folds import FOLDS, fold
from leadsheet.guitar import resonance
from leadsheet.guitar import tuningnet as tn

WAYS = tn.WAYS


def frames(song):
    from benchmark import run, score, tabs
    from leadsheet.sound import pitch
    tab, fit, _ = run.lined_up(song.id)
    out = run.folder(song.id)
    cents = int((out / "cents.txt").read_text())
    if abs(cents) >= pitch.MIN_CENTS:
        out = out / f"retuned{cents:+d}"
    views = []
    for name, rate in resonance.VIEWS:
        with np.load(out / f"feat_{name}.npz") as f:
            views.append(resonance.pool(f, rate))
    x = resonance.combine(views)
    if tab.spans is not None:
        t = np.arange(x.shape[1])
        when = run.heard_when(song.id, fit)
        x = x[:, run.taught(tab, when, t, duration=1)]
    return x, score.opens(tabs.main_guitar(tab))


def fit(x, target, weights, prior=tn.USUAL, ridge=5.):
    at = np.arange(len(target))
    x = x - x.mean(1, keepdims=True)
    scale = np.maximum(np.sqrt(np.average((x * x).mean(1), axis=0, weights=weights)), 1e-6)
    x = x / scale

    def loss(w):
        scores = x @ w + prior
        logp = scores - logsumexp(scores, axis=1, keepdims=True)
        error = np.exp(logp)
        error[at, target] -= 1
        return (-(weights @ logp[at, target]) + ridge * (w @ w) / 2,
                np.einsum("i,ij,ijk->k", weights, error, x) + ridge * w)

    result = minimize(loss, np.zeros(len(scale)), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Tuning profile fit failed: {result.message}")
    return result.x / scale


def teach():
    songs = catalog.lessons()
    held = {who(s.artist) for s in catalog.load() if s.split != "train"}
    catalog.demand([s.id for s in songs], "tuning profiles")
    lookup = {tuple(o): i for i, o in enumerate(WAYS)}
    artists, used, x, target = {}, [], [], []
    for song in songs:
        artist = who(song.artist)
        k = fold(song.artist)
        if artist in held or artists.setdefault(artist, k) != k:
            raise ValueError("Check artist groups and set LEADSHEET_SUPPLEMENT=train-artists")
        views, truth = frames(song)
        # Learn the relative weights on the established vocabulary only.
        # Extra intervals have no tuning-specific parameters or labels.
        if truth in lookup and views.shape[1]:
            x.append(resonance.clues(resonance.activity(views)[1], WAYS).reshape(len(WAYS), -1))
            target.append(lookup[truth])
            used.append(song)
    x, target = np.stack(x), np.array(target)
    folds = np.array([fold(s.artist) for s in used])
    for k in [*range(FOLDS), None]:
        take = folds != k if k is not None else np.ones(len(folds), bool)
        weights = fit(x[take], target[take], np.ones(take.sum()))
        path = tn.WEIGHTS if k is None else catalog.DATA / f"tuningnet-fold{k}.pt"
        torch.save({"resonance": torch.from_numpy(weights)}, path)
        print(path.name, int(take.sum()), "lessons", flush=True)
    catalog.keep_learned("tuning_ear", used)


if __name__ == "__main__":
    teach()
