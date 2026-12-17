"""Where voicings go wrong on GuitarSet: each ground-truth chord segment's held
shape against the shape the engine wrote for it, by kind of error.

    python -m bench.voicing_errors [split] [key=value engine options ...]
"""
import json
import sys
from collections import Counter
from pathlib import Path

from bench import engines, metrics
from bench.run import gs_tracks

TUNING = metrics.TUNING


def kind(gt, est):
    if list(est) == list(gt):
        return "exact"
    gp = {TUNING[k] + f for k, f in enumerate(gt) if f is not None}
    ep = {TUNING[k] + f for k, f in enumerate(est) if f is not None}
    if gp == ep:
        return "same notes, other strings"
    if {p % 12 for p in gp} == {p % 12 for p in ep}:
        if ep > gp:
            return "same chord, extra strings"
        if ep < gp:
            return "same chord, missing strings"
        lo = min(gp) % 12 == min(ep) % 12
        return "same chord, other voicing" + ("" if lo else " (other bass)")
    if ep > gp:
        return "extra note(s)"
    if ep < gp:
        return "missing note(s)"
    if {p % 12 for p in gp} & {p % 12 for p in ep}:
        return "other chord (shares notes)"
    return "other chord"


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    opts = dict(a.split("=", 1) for a in sys.argv[2:])
    c, examples = Counter(), {}
    for t in gs_tracks(split, "comp"):
        truth = json.loads((t / "truth.json").read_text())
        out = Path(__file__).resolve().parent / "runs" / "v2" / t.name
        res = engines.v2(t, out, truth, opts)
        gt = metrics.gt_shapes(truth["notes"], truth["chords_performed"], min_share=0.25)
        est = [(s["start"], s["end"], s["shape"]) for s in res["segments"]]
        for s, e, lab, shape in gt:
            if sum(f is not None for f in shape) < 2:
                continue
            best, bo = None, 0
            for es, ee, sh in est:
                ov = min(e, ee) - max(s, es)
                if ov > bo:
                    best, bo = sh, ov
            k = kind(shape, best) if best is not None else "no chord"
            c[k] += e - s
            examples.setdefault(k, []).append((t.name, lab, shape, best))
    tot = sum(c.values())
    for k, v in c.most_common():
        print(f"{k:34s} {v / tot:6.1%}")
    for k in c:
        if k != "exact":
            print("\n", k)
            for ex in examples[k][:6]:
                print("   ", ex)


if __name__ == "__main__":
    main()
