"""Train-only cache and cross-fitting controls for pitch profiles."""
import numpy as np

from leadsheet.guitar import resonance, tuningnet as tn
from models.tuningnet.profiles import WAYS, frames, fit


def clues(x, ways=WAYS):
    return resonance.clues(resonance.activity(x)[1], ways)


def crossed(ds, x, weight, prior=tn.USUAL, ridge=5.):
    lookup = {tuple(o): i for i, o in enumerate(WAYS)}
    target = np.array([lookup.get(tuple(d["truth"]), -1) for d in ds])
    folds = np.array([d["fold"] for d in ds])
    out = np.zeros(x.shape[:2])
    for k in range(5):
        use = (folds != k) & (target >= 0) & (weight > 0)
        w = fit(x[use], target[use], weight[use], prior, ridge)
        out[folds == k] = x[folds == k] @ w + prior
    return out


if __name__ == "__main__":
    from benchmark import catalog
    from models.common.folds import fold
    from .cache import ROOT
    import time
    for i, song in enumerate(catalog.lessons()):
        path = ROOT / f"maps-{song.id}.npz"
        if path.exists():
            continue
        t = time.monotonic()
        x, truth = frames(song)
        with path.with_suffix(".tmp").open("wb") as file:
            np.savez(file, x=x, truth=truth, fold=fold(song.artist))
        path.with_suffix(".tmp").replace(path)
        print(i, x.shape[1], round(time.monotonic()-t, 3), flush=True)
