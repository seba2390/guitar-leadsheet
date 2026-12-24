"""Is a new result good enough to go in? No score may fall for a gain in another.

    python -m benchmark.compare v2 deformer                      two results of benchmark.run (--tag), on the songs both have
    python -m benchmark.compare v2 deformer --set validation     on those of one split

Exits with 1 when any score is more than --allow points (1) below the old one.
"""
import argparse
import json
import sys

import numpy as np

from . import catalog
from .run import RESULTS
from .scores import METRICS


def compare(old, new, allow=1.0):
    """[(measure, songs, old, new, fell too far)], in percent; old and new: {song: its scores}."""
    rows = []
    for m in METRICS:
        both = [i for i in old if i in new and m in old[i] and m in new[i]]
        if both:
            a, b = (100 * float(np.mean([r[i][m] for i in both])) for r in (old, new))
            rows.append((m, len(both), a, b, b < a - allow))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--allow", type=float, default=1.0, help="points a score may fall")
    ap.add_argument("--set", choices=catalog.SPLITS, help="only the songs of this split")
    args = ap.parse_args()
    split = {s.id: s.split for s in catalog.load()}
    old, new = ({i: s["scores"] for i, s in json.loads((RESULTS / f"{t}.json").read_text())["songs"].items()
                 if not args.set or split.get(i) == args.set}
                for t in (args.old, args.new))
    rows = compare(old, new, args.allow)
    for m, n, a, b, fell in rows:
        print(f"{METRICS[m]:40s} {n:4d} songs {a:6.1f} {b:6.1f}  {b - a:+5.1f}{'  WORSE' if fell else ''}")
        if fell:
            worst = sorted((new[i][m] - old[i][m], i) for i in old if i in new and split.get(i) == "train"
                           and m in old[i] and m in new[i])[:3]
            print("      most in " + ", ".join(f"{i} {100 * d:+.0f}" for d, i in worst if d < 0))
    sys.exit(any(r[-1] for r in rows))


if __name__ == "__main__":
    main()
