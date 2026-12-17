"""Side by side: ground truth vs engine output for one GuitarSet track."""
import json, sys
from pathlib import Path
from bench import metrics
from bench.engines import ENGINES

tid = sys.argv[1]
engine = sys.argv[2] if len(sys.argv) > 2 else "v2"
opts = dict(o.split("=", 1) for o in sys.argv[3:])
track = Path("bench/data/guitarset/tracks") / tid
truth = json.loads((track / "truth.json").read_text())
out = Path("bench/runs") / engine / tid
res = ENGINES[engine](track, out, truth, opts)
gt = metrics.gt_shapes(truth["notes"], truth["chords_performed"])
print(f"key {truth['key']} -> {res['key']}; bpm {truth['tempo']} -> {res['bpm']}; meter {truth['meter']} -> {res.get('meter_label', res['meter'])}")
for (s, e, lab, shape), (_, _, ins) in zip(gt, truth["chords_instructed"]):
    est = [(es, ee, l) for es, ee, l in res["chords"] if min(e, ee) - max(s, es) > 0.1]
    shp = [sh for es, ee, sh in res["shapes"] if min(e, ee) - max(s, es) > 0.1]
    fmt = lambda sh: "-".join("x" if f is None else str(f) for f in sh)
    print(f"{s:6.2f}-{e:6.2f} {ins:9s} {lab:16s} {fmt(shape):18s} | " +
          "  ".join(f"{l}@{es:.1f} {fmt(sh)}" for (es, ee, l), sh in zip(est, shp)))
