"""Paired train changes, keeping all songs from an artist together."""
import argparse
from collections import defaultdict
import json

import numpy as np

from benchmark import catalog
from benchmark.admission.isolated import who
from models.common.folds import fold
from .replay import ROOT


def paired(rows, songs, mode, key):
    artists, folds = defaultdict(list), defaultdict(list)
    for song in songs:
        result = rows[song.id]
        old, new = result["base"]["scores"], result[mode]["scores"]
        if (key in old) != (key in new):
            raise ValueError(f"Different eligibility for {key}")
        if key in old:
            delta = 100 * (new[key] - old[key])
            artists[who(song.artist)].append(delta)
            folds[fold(song.artist)].append(delta)
    d = np.array([np.mean(group) for group in artists.values()])
    boot = np.random.default_rng(17).choice(d, (10000, len(d))).mean(1)
    return np.round([*(np.mean(folds[k]) for k in sorted(folds)), len(d), (d > 1e-6).sum(),
                     d.mean(), d.std(ddof=1), *np.percentile(boot, [2.5, 97.5]), np.sort(d)[:-2].mean()], 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    args = parser.parse_args()
    rows = json.loads((ROOT / f"{args.tag}.json").read_text())
    songs = catalog.train_songs()
    if set(rows) != {s.id for s in songs}:
        raise ValueError("Expected the complete train roster")
    print("fold changes, artists, improved, artist mean, SD, 95% interval, without two largest gains")
    for mode in next(iter(rows.values())):
        if mode != "base":
            for key in ("notes_f", "main_f", "tab_f", "tab_r", "fret", "shape"):
                print(mode, key, paired(rows, songs, mode, key))
