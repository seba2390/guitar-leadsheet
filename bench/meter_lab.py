"""Meter in isolation: re-run the meter tracker on cached beat activations and
show what it decides, per tuning song of benchmark/ (and the evidence it decides from).

    .venv/bin/python -m bench.meter_lab [key=value ...]
"""
import sys

import numpy as np

from benchmark import catalog
from leadsheet import meter

opts = dict(a.split("=", 1) for a in sys.argv[1:])
ok = n = 0
for song in catalog.load():
    act_f = catalog.DATA / "runs" / song.id / "feat_downbeats.npz"
    if song.split != "tuning" or song.traits != "file" or not act_f.exists():
        continue
    act = np.load(act_f)["act"]
    r = meter.track(act, {"meter": "auto", **opts})
    sub = meter.subdivision(act, np.array(r["beats"]))
    hit = catalog.METERS.get(r["meter"]) == song.meter_class
    ok += hit
    n += 1
    print(f"{'ok ' if hit else 'XX '} {song.id[:40]:40s} truth {song.meter:5s} est {r['meter']:5s} "
          f"bpm {r['bpm']:6.1f} triplet {sub['triplet']:.2f} even {sub['even']:.2f} feel {r['feel']}")
print(f"meter {ok}/{n} = {ok / max(n, 1):.3f}")
