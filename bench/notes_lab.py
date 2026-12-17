"""Note events from Basic Pitch's cached posteriorgrams with other thresholds,
scored against GuitarSet's notes (onset F), without running the network again.

    python -m bench.notes_lab dev onset=0.5 frame=0.3 min_ms=60
"""
import json
import sys
from pathlib import Path

import numpy as np

from bench import metrics
from bench.run import gs_tracks

RUNS = Path(__file__).resolve().parent / "runs" / "v2"


def notes_from(npz, onset=0.5, frame=0.3, min_ms=60, melodia=True):
    from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
    from basic_pitch.note_creation import model_output_to_notes
    d = np.load(npz)
    out = {"note": d["note"].astype(np.float32), "onset": d["onset"].astype(np.float32),
           "contour": np.zeros((len(d["note"]), 264), np.float32)}
    frames = int(np.round(min_ms / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP))
    _, ev = model_output_to_notes(out, onset_thresh=onset, frame_thresh=frame, min_note_len=frames,
                                  min_freq=70.0, max_freq=1400.0, include_pitch_bends=False,
                                  melodia_trick=melodia)
    return [{"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)} for s, e, p, a, *_ in ev]


def score(split, **kw):
    rows = []
    for t in gs_tracks(split, "comp"):
        npz = RUNS / t.name / "feat_basicpitch.npz"
        if not npz.exists():
            continue
        truth = json.loads((t / "truth.json").read_text())
        rows.append(metrics.note_scores(truth["notes"], notes_from(npz, **kw)))
    return {k: round(float(np.nanmean([r[k] for r in rows])), 3) for k in ("note_f", "note_p", "note_r")}, len(rows)


if __name__ == "__main__":
    kw = {k: float(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])}
    if "melodia" in kw:
        kw["melodia"] = bool(kw["melodia"])
    print(kw, score(sys.argv[1], **kw))
