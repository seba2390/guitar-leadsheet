"""Spotify's Basic Pitch, which transcribed the notes up to 0.1.2: kept to compare
with (`pip install basic-pitch`)."""
import json
from pathlib import Path

import numpy as np

from leadsheet.features import _cache_npz


def basic_pitch(wav: Path, out: Path, fresh=False, onset_threshold=0.5, frame_threshold=0.3,
                min_note_ms=60):
    """Basic Pitch posteriorgrams (note, onset: frames x 88, with frame times) and its note events."""
    npz = out / "feat_basicpitch.npz"
    notes_json = out / "notes.json"

    def run():
        import contextlib
        import io
        from basic_pitch.inference import predict
        with contextlib.redirect_stdout(io.StringIO()):  # it prints tensor debug info
            model_output, midi, events = predict(
                str(wav), onset_threshold=onset_threshold, frame_threshold=frame_threshold,
                minimum_note_length=min_note_ms, minimum_frequency=70.0, maximum_frequency=1400.0)
        notes = [{"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)}
                 for s, e, p, a, *_ in events]
        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        notes_json.write_text(json.dumps(notes))
        try:
            midi.write(str(out / "guitar_notes.mid"))
        except Exception:
            pass
        from basic_pitch.note_creation import model_frames_to_time
        n = model_output["note"].shape[0]
        return {"note": model_output["note"].astype(np.float16),
                "onset": model_output["onset"].astype(np.float16),
                "times": model_frames_to_time(n).astype(np.float32)}

    if fresh or not notes_json.exists():
        npz.unlink(missing_ok=True)
    data = _cache_npz(npz, run, fresh)
    if (onset_threshold, frame_threshold, min_note_ms) == BP_RUN:
        notes = json.loads(notes_json.read_text())
    else:  # other thresholds: note events again from the cached posteriorgrams
        notes = notes_from_posteriorgrams(data, onset_threshold, frame_threshold, min_note_ms)
    return {"note": data["note"].astype(np.float32), "onset": data["onset"].astype(np.float32),
            "times": data["times"], "notes": notes}


BP_RUN = (0.5, 0.3, 60)  # the thresholds notes.json is made with


def notes_from_posteriorgrams(data, onset=0.5, frame=0.3, min_ms=60):
    from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP
    from basic_pitch.note_creation import model_output_to_notes
    out = {"note": np.asarray(data["note"], np.float32), "onset": np.asarray(data["onset"], np.float32),
           "contour": np.zeros((len(data["note"]), 264), np.float32)}
    frames = int(np.round(min_ms / 1000 * AUDIO_SAMPLE_RATE / FFT_HOP))
    _, ev = model_output_to_notes(out, onset_thresh=onset, frame_thresh=frame, min_note_len=frames,
                                  min_freq=70.0, max_freq=1400.0, include_pitch_bends=False)
    notes = [{"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)} for s, e, p, a, *_ in ev]
    notes.sort(key=lambda n: (n["start"], n["pitch"]))
    return notes
