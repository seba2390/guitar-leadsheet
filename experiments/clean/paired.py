"""Compare complete non-release runs on the same songs, with uncertainty by artist.

python -m experiments.clean.paired v017 clean
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from benchmark import catalog, run, scores
from models.stringnet.compare import interval


def read(tag, songs):
    rows = json.loads((run.RESULTS / f"{tag}.json").read_text())["songs"]
    if rows.keys() != songs.keys():
        raise ValueError(f"{tag}: expected exactly the current train and validation songs")
    return {i: r["scores"] for i, r in rows.items()}


def report(old, new, songs):
    for split in ("train", "validation"):
        print(f"\n{split:10s}      n  artists    old    new  change    SD   95% paired interval")
        for metric in scores.METRICS:
            ids = [i for i, s in songs.items() if s.split == split and metric in old[i]]
            if set(ids) != {i for i, s in songs.items() if s.split == split and metric in new[i]}:
                raise ValueError(f"{split}: eligibility changed for {metric}")
            if not ids:
                continue
            a, b = (np.array([rows[i][metric] for i in ids]) * 100 for rows in (old, new))
            changes = defaultdict(list)
            for i, delta in zip(ids, b - a):
                changes[songs[i].artist].append(delta)
            spread = f"{np.std(b - a, ddof=1):5.1f}" if len(ids) > 1 else "    -"
            bounds = "-"
            if len(changes) > 1:
                low, high = interval(changes)
                bounds = f"{low:+.1f} to {high:+.1f}"
            print(f"{metric:14s} {len(ids):2d} {len(changes):8d} {a.mean():6.1f} {b.mean():6.1f} "
                  f"{(b - a).mean():+7.1f} {spread}   {bounds}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    args = parser.parse_args()
    songs = {s.id: s for s in catalog.load() if s.split in ("train", "validation")}
    report(read(args.old, songs), read(args.new, songs), songs)
