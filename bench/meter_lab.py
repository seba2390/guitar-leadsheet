"""Meter in isolation: re-run the meter tracker on cached beat activations and
show what it decides, per song (and the evidence it decides from).

    .venv/bin/python -m bench.meter_lab [key=value ...]
"""
import json
import sys
from pathlib import Path

import numpy as np

from leadsheet import meter

ROOT = Path(__file__).resolve().parent
opts = dict(a.split("=", 1) for a in sys.argv[1:])
ok = n = 0
for d in sorted((ROOT / "data" / "songs").iterdir()):
    truth_f, act_f = d / "truth.json", ROOT / "runs" / "v2" / d.name / "feat_downbeats.npz"
    if not (truth_f.exists() and act_f.exists()):
        continue
    truth = json.loads(truth_f.read_text())
    if not truth.get("meter"):
        continue
    act = np.load(act_f)["act"]
    r = meter.track(act, {"meter": "auto", **opts})
    sub = meter.subdivision(act, np.array(r["beats"]))
    same = {"6/8": "12/8"}
    hit = same.get(r["meter"], r["meter"]) == same.get(truth["meter"], truth["meter"])
    ok += hit
    n += 1
    print(f"{'ok ' if hit else 'XX '} {d.name[:40]:40s} truth {truth['meter']:5s} est {r['meter']:5s} "
          f"bpm {r['bpm']:6.1f} triplet {sub['triplet']:.2f} even {sub['even']:.2f} feel {r['feel']}")
print(f"meter {ok}/{n} = {ok / max(n, 1):.3f}")
