"""Model outputs the analysis is built from, each computed once and cached.

Everything here is a raw network output (activations / posteriors), not a
decision: the decisions are made later, jointly, in `chords`, `meter` and
`voicing`. That keeps the expensive part (the networks) to a single pass and
lets the cheap part be tuned against the benchmark.
"""
import os
import warnings
import zipfile
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def _cache_npz(path: Path, fn, fresh=False):
    if path.exists() and not fresh:
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    data = fn()
    _save(path, data)
    return data


def _save(path, data):
    """Written under another name first, so that stopping halfway leaves no broken file."""
    part = path.with_name(f"{path.stem}.{os.getpid()}.part.npz")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:  # np.savez_compressed takes far longer
        for k, v in data.items():
            with z.open(f"{k}.npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
    os.replace(part, path)


def downbeat_activations(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom RNN beat / downbeat activations, 100 fps, columns (beat, downbeat)."""
    def run():
        from . import madnet
        return {"act": madnet.downbeats(wav).astype(np.float32)}
    return _cache_npz(out / "feat_downbeats.npz", run, fresh)["act"]


def beat_this(wav: Path, out: Path, fresh=False, device=None):
    """Beat This! activations, in the same form as `downbeat_activations`."""
    from ..rhythm import beatnet
    return _cache_npz(out / f"feat_beatthis_{beatnet.MODEL}.npz",
                      lambda: {"act": beatnet.predict(wav, device)}, fresh)["act"]


def merge_beats(a, b, w=0.5):
    """Two trackers' activations as one: their weighted mean, frame by frame."""
    n = min(len(a), len(b))
    out = a.copy()
    out[:n] = (1 - w) * a[:n] + w * b[:n]
    return out


def chord_potentials(wav: Path, out: Path, fresh=False, device=None) -> np.ndarray:
    """madmom's CNN chord features pushed through its CRF's observation layer:
    per-frame (10 fps) log-softmax over 25 classes in madmom order
    (A..G# major, A..G# minor, N)."""
    def run():
        from madmom.features.chords import CRFChordRecognitionProcessor

        from . import madnet
        feats = madnet.chord_features(wav, device)
        crf = CRFChordRecognitionProcessor().processors[0]
        z = feats @ crf.W + crf.c
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return {"logp": logp.astype(np.float32)}
    return _cache_npz(out / "feat_chords.npz", run, fresh)["logp"]


def chord_network(wav: Path, out: Path, fresh=False):
    """lv-chordia's triad and seventh probabilities, 43 frames a second."""
    from ..harmony import chordnet
    data = _cache_npz(out / "feat_lvchordia.npz", lambda: {k: v.astype(np.float16) for k, v in chordnet.predict(wav).items()}, fresh)
    return {"triad": data["triad"].astype(np.float32), "seventh": data["seventh"].astype(np.float32),
            "fps": chordnet.FPS}


def deep_chroma(wav: Path, out: Path, fresh=False) -> np.ndarray:
    """madmom's deep chroma (10 fps, 12 bins starting at A)."""
    def run():
        from . import madnet
        return {"chroma": madnet.deep_chroma(wav).astype(np.float32)}
    return _cache_npz(out / "feat_chroma.npz", run, fresh)["chroma"]


def key_probabilities(wav: Path, out: Path, fresh=False, device=None) -> np.ndarray:
    """madmom CNN key posteriors, 24 classes (A major, A minor, A# major, ...)."""
    def run():
        from . import madnet
        return {"p": madnet.key_probabilities(wav, device).astype(np.float32)}
    return _cache_npz(out / "feat_key.npz", run, fresh)["p"]


def fretnet(wav: Path, out: Path, fresh=False, device=None):
    """FretNet's per-string fret probabilities (frames x 6 x classes) and onset
    probabilities (frames x 6), or None when its weights are not installed."""
    from ..guitar import fretnet as fn
    if not fn.available():
        return None
    # named after the weights, so a new model never reads an old model's output
    npz = out / f"feat_fretnet_{fn.weights_id()}.npz"
    if npz.exists() and not fresh:
        d = np.load(npz)
        return {"frets": d["frets"].astype(np.float32), "onsets": d["onsets"].astype(np.float32)}
    frets, onsets, _ = fn.predict(wav, device)
    _save(npz, {"frets": frets.astype(np.float16), "onsets": onsets.astype(np.float16)})
    return {"frets": frets, "onsets": onsets}


def second_listener(mix: Path, out: Path, fresh=False, device=None):
    """MuScriptor's notes, or None where neither it nor its notes are there."""
    from ..notes import muscriptor_notes as mn
    kept = out / "feat_muscriptor.npz"
    if not kept.exists() and not mn.available():
        return None
    return mn.notes(_cache_npz(kept, lambda: mn.predict(mix, device), fresh and mn.available()))


def whole_band(wav: Path, out: Path, fresh=False, device=None):
    """What Dettato hears of every instrument (dettato.predict), or None when it isn't there and can't be
    downloaded: a song must not fail for it."""
    from ..notes import dettato
    kept = out / "feat_dettato_maps.npz"
    if not kept.exists():
        try:
            dettato.fetch()
        except (OSError, RuntimeError) as e:
            print(f"the tab does without Dettato: {e}", flush=True)
            return None
    heard = _cache_npz(kept, lambda: {k: v.astype(np.float16) for k, v in dettato.predict(wav, device).items()}, fresh)
    return {k: v.astype(np.float32) for k, v in heard.items()}


def by_itself(wav: Path, out: Path, fresh=False, device=None, name="alone"):
    """What the guitar network and Dettato hear in the guitar alone (separate.alone or .clean): their onsets and frames."""
    from ..notes import dettato
    from ..notes import guitarnet as gn
    net = _cache_npz(out / f"feat_{name}_guitarnet.npz", lambda: {k: v.astype(np.float16) for k, v in gn.predict(wav, device).items()
                                                                if k in ("onset", "frame")}, fresh)
    heard = _cache_npz(out / f"feat_{name}_dettato.npz", lambda: {k: v.astype(np.float16) for k, v in dettato.predict(wav, device).items()
                                                                if k in ("onset", "onset2", "frame")}, fresh)
    return tuple({k: v.astype(np.float32) for k, v in x.items()} for x in (net, heard))


def guitar_notes(wav: Path, out: Path, fresh=False, device=None, onset_threshold=0.4, second=None):
    """What the guitar network hears: the probability that each of 88 notes sounds
    and starts (frames x 88, with frame times), the note events, and all of its output. `second`: another
    transcriber's notes, to merge with them (ensemble)."""
    from ..notes import ensemble
    from ..notes import guitarnet as gn

    def run():
        return {k: v.astype(np.float16) for k, v in gn.predict(wav, device).items()}

    data = {k: v.astype(np.float32) for k, v in _cache_npz(out / "feat_guitarnet.npz", run, fresh).items()}
    if second:
        notes = ensemble.merge(*(gn.notes(data, k) for k in (ensemble.SURE, ensemble.LIKELY, ensemble.FAINT)), second)
    else:
        notes = gn.notes(data, onset_threshold)
    return {"note": data["frame"], "onset": data["onset"], "times": np.arange(len(data["frame"]), dtype=np.float32) / gn.FPS,
            "notes": notes, "all": data}
