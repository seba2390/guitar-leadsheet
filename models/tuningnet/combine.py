"""What the networks and clues are worth together, on top of today's finder; how much each counts is learned five-fold by artist.

python -m models.tuningnet.combine hears1 deaf1 hears1+lownet hears1+chromagram ..."""
import sys

import numpy as np

from ..stringnet import data
from . import clues, vote, ways
from .train import RUNS, kind


def signs(name, songs):
    """songs x tunings x numbers"""
    if (RUNS / name / "says.npz").exists():
        with np.load(RUNS / name / "says.npz") as f:
            return np.array([f[d["id"]].mean(0)[:, None] for d in songs])
    if name == "lownet":
        with np.load(data.FOLDER / "tuning-lownet.npz") as f:
            return f["x"][[f["ids"].tolist().index(d["id"]) for d in songs]]
    for file in ("tuning-clues.npz", "tuning-more-clues.npz"):
        with np.load(data.FOLDER / file) as f:
            for k in f.files:
                if k != "ids" and name in k:
                    return f[k][[f["ids"].tolist().index(d["id"]) for d in songs]]
    raise SystemExit(f"unknown: {name}")


def widened(x):
    """a clue that was measured only for the usual tunings says nothing of the rare ones"""
    return x if x.shape[1] == len(ways.WAYS) else np.concatenate([x, np.repeat(x.mean(1, keepdims=True), len(ways.WAYS) - x.shape[1], 1)], 1)


def main():
    songs = [{k: d[k] for k in ("id", "opens", "finder", "fold")} for d in vote.songs()]
    truth, kinds = [tuple(d["opens"]) for d in songs], np.array([kind(d["opens"]) for d in songs])
    usually, old = np.repeat(ways.USUAL[None], len(songs), 0), np.array([ways.finder(d["finder"]) for d in songs])
    before = clues.tell("today's finder", None, songs, old, truth, kinds)
    for what in sys.argv[1:]:
        x = np.concatenate([widened(signs(n, songs)) for n in what.split("+")], 2)
        clues.tell(f"{what}, without the finder", x, songs, usually, truth, kinds, before)
        for hold in (1., 5., 20.):
            clues.tell(f"{what} + the finder, held {hold:g}", np.concatenate([x, usually[..., None]], 2), songs, old, truth, kinds, before, hold)


if __name__ == "__main__":
    main()
