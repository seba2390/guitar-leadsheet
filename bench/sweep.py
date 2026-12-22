"""Try many engine settings at once on GuitarSet, from cached network outputs.

    python -m bench.sweep dev 8 "" w_notes=3 w_notes=3,w_crf=0.6     # split, jobs, one setting per argument

Prints one line of scores per setting; tune on dev, look at test once at the end.
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

COLS = ("chord_root chord_majmin chord_sevenths chord_tetrads key_exact tempo_acc1 beat_f downbeat_f meter_acc "
        "note_f string_acc_matched shape_exact held_shape_exact pitchset pcset pitch_jaccard").split()


def _remember_beats():
    """Decoding the beats is most of the time, and most settings leave them alone:
    keep each result on disk, by its input."""
    import copy
    import hashlib
    import pickle

    from leadsheet import meter
    from .run import BENCH
    folder = BENCH / "runs" / "beats"
    folder.mkdir(parents=True, exist_ok=True)
    track, keys = meter.track, ("meter", "min_bpm", "max_bpm", "shuffle_bpm")

    def cached(act, options=None):
        opts = {k: str((options or {}).get(k)) for k in keys}
        f = folder / (hashlib.sha1(act.tobytes() + json.dumps(opts).encode()).hexdigest() + ".pkl")
        if f.exists():
            return copy.deepcopy(pickle.loads(f.read_bytes()))
        res = track(act, options)
        tmp = f.with_suffix(f".{os.getpid()}")
        tmp.write_bytes(pickle.dumps(res))
        tmp.replace(f)
        return res
    meter.track = cached


def _one(job):
    k, track, opts = job
    import torch
    torch.set_num_threads(1)
    from .engines import ENGINES
    from .run import BENCH, evaluate_gs
    truth = json.loads((track / "truth.json").read_text())
    try:
        return k, track.name, evaluate_gs(truth, ENGINES["v2"](track, BENCH / "runs" / os.environ.get("RUNS", "v2") / track.name, truth, opts))
    except Exception as e:
        return k, track.name, f"{track.name} {opts} {e!r}"[:300]


def objective(s):
    """One number to tune by: chords, and the shapes that go with them."""
    return (s["chord_root"] + s["chord_majmin"] + s["chord_sevenths"] + 0.5 * s["chord_tetrads"]
            + 0.5 * s["shape_exact"] + 0.5 * s["held_shape_exact"] + 0.5 * s["pitch_jaccard"])


def main():
    from .run import gs_tracks
    split, jobs, settings = sys.argv[1], int(sys.argv[2]), sys.argv[3:] or [""]
    todo = [(k, t, dict(o.split("=", 1) for o in s.split(",") if o))
            for k, s in enumerate(settings) for t in gs_tracks(split, "comp")]
    rows = {}
    with get_context("spawn").Pool(jobs, _remember_beats) as pool:
        for k, name, sc in pool.imap_unordered(_one, todo, chunksize=2):
            if isinstance(sc, str):
                pool.terminate()
                sys.exit(f"stopped: {sc}")
            rows.setdefault(k, []).append(sc)
    print("obj   " + " ".join(c.replace("chord_", "").replace("_exact", "").replace("_acc", "")[:8].rjust(8) for c in COLS))
    for k, s in enumerate(settings):
        m = {c: float(np.nanmean([r.get(c, np.nan) for r in rows[k]])) for c in COLS}
        print(f"{objective(m):.3f} " + " ".join(f"{m[c]:8.3f}" for c in COLS) + f"  {s or 'as is'} ({len(rows[k])})", flush=True)


if __name__ == "__main__":
    main()
