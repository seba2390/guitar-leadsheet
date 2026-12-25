"""Where two whole-song decisions differ, on exactly the same train artists after placing.

python -m models.stringnet.compare gridshort passage-pilot-mix
"""
import argparse
import pickle
from collections import defaultdict

import numpy as np

from leadsheet.guitar import tab
from . import train, whole


def placed(d, answer, share):
    """The string of each input note or -1 if the hand could not play it."""
    costs = (1 - share) * np.minimum(d["engine"], 60) - share * np.maximum(answer, -60)
    return whole.strings(d, costs)


def regions(d):
    t = d["start"]
    fret = d["pitch"] - d["opens"][d["string"]]
    alone = np.searchsorted(t, t + tab.GROUP_S) - np.searchsorted(t, t - tab.GROUP_S) == 1
    return {"all": fret >= 0, "open": fret == 0, "1-4": (fret > 0) & (fret <= 4), "5-7": (fret >= 5) & (fret <= 7),
            "8-9": (fret >= 8) & (fret < 10), "10+": fret >= 10, "alone": alone, "chord": ~alone,
            "few open": np.full(len(t), (fret == 0).mean() < .02)}


def interval(changes, draws=10000):
    """Bootstrap whole artists. Keep the mean over songs, giving each song one vote."""
    totals = np.array([sum(v) for v in changes.values()])
    count = np.array([len(v) for v in changes.values()])
    samples = np.random.default_rng(42).integers(len(count), size=(draws, len(count)))
    return np.percentile(totals[samples].sum(1) / count[samples].sum(1), [2.5, 97.5])


def compare(old, new, share=.7):
    artists = whole.known()
    if not artists or set(old) != set(new) or set(new) != set(artists):
        raise ValueError("Both runs must cover the same complete set of train songs")
    changes, scores = defaultdict(list), defaultdict(list)
    for song, artist in artists.items():
        d = whole.read(song, "notes")
        before, after = (placed(d, answers[song], share) == d["string"] for answers in (old, new))
        for name, rows in regions(d).items():
            if rows.sum() >= train.LEAST or name == "all":
                scores[name].append([100 * x[rows].mean() for x in (before, after, ~before & after, before & ~after)])
        changes[artist].append(100 * (after.mean() - before.mean()))
    print("               songs     old     new   fixed    lost")
    for name, rows in scores.items():
        print(f"{name:15} {len(rows):4d}", *(f"{v:7.2f}" for v in np.mean(rows, 0)))
    low, high = interval(changes)
    print(f"95% interval by artist ({len(changes)} artists): {low:+.2f} to {high:+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--share", type=float, default=.7)
    args = parser.parse_args()
    compare(*(pickle.loads((whole.FOLDER / f"{run}.weighed.pkl").read_bytes()) for run in (args.old, args.new)), share=args.share)


if __name__ == "__main__":
    main()
