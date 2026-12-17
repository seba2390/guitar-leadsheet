"""Model outputs the analysis is built from, each computed once and cached.

Everything here is a raw network output (activations / posteriors), not a
decision: the decisions are made later, jointly, in `chords`, `meter` and
`voicing`. That keeps the expensive part (the networks) to a single pass and
lets the cheap part be tuned against the benchmark.
"""
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

BP_FPS = 22050 / 256  # Basic Pitch frame rate (~86 fps)
BP_MIDI0 = 21  # Basic Pitch's 88 note bins start at A0


def _cache_npz(path: Path, fn, fresh=False):
    if path.exists() and not fresh:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    data = fn()
    np.savez_compressed(path, **data)
    return data


def downbeat_activations(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom RNN beat / downbeat activations, 100 fps, columns (beat, downbeat)."""
    def run():
        from madmom.features.downbeats import RNNDownBeatProcessor
        return {"act": RNNDownBeatProcessor()(str(wav)).astype(np.float32)}
    return _cache_npz(out / "feat_downbeats.npz", run, fresh)["act"]


def chord_potentials(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom's CNN chord features pushed through its CRF's observation layer:
    per-frame (10 fps) log-softmax over 25 classes in madmom order
    (A..G# major, A..G# minor, N)."""
    def run():
        from madmom.features.chords import CNNChordFeatureProcessor, CRFChordRecognitionProcessor
        feats = CNNChordFeatureProcessor()(str(wav))
        crf = CRFChordRecognitionProcessor().processors[0]
        z = feats @ crf.W + crf.c
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return {"logp": logp.astype(np.float32)}
    return _cache_npz(out / "feat_chords.npz", run, fresh)["logp"]


def deep_chroma(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom's deep chroma (10 fps, 12 bins starting at A)."""
    def run():
        from madmom.audio.chroma import DeepChromaProcessor
        return {"chroma": DeepChromaProcessor()(str(wav)).astype(np.float32)}
    return _cache_npz(out / "feat_chroma.npz", run, fresh)["chroma"]


def key_probabilities(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom CNN key posteriors, 24 classes (A major, A minor, A# major, ...)."""
    def run():
        from madmom.features.key import CNNKeyRecognitionProcessor
        return {"p": np.asarray(CNNKeyRecognitionProcessor()(str(wav)), np.float32).ravel()}
    return _cache_npz(out / "feat_key.npz", run, fresh)["p"]


def fretnet(wav: Path, out: Path, fresh=False, device=None):
    """FretNet's per-string fret probabilities (frames x 6 x classes) and onset
    probabilities (frames x 6), or None when its weights are not installed."""
    from . import fretnet as fn
    if not fn.available():
        return None
    # named after the weights, so a new model never reads an old model's output
    npz = out / f"feat_fretnet_{fn.weights_id()}.npz"
    if npz.exists() and not fresh:
        d = np.load(npz)
        return {"frets": d["frets"].astype(np.float32), "onsets": d["onsets"].astype(np.float32)}
    frets, onsets, _ = fn.predict(wav, device)
    np.savez_compressed(npz, frets=frets.astype(np.float16), onsets=onsets.astype(np.float16))
    return {"frets": frets, "onsets": onsets}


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
