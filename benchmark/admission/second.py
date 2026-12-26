"""Is there a second guitar that the tab doesn't have there? Three signs in the separated guitar, none of them proof.

A separator gives all guitars as one, so what it gives in a passage is compared with what the tab says one guitar plays:
`other`, how much of the loud pitches no written note explains; `crowd`, how many pitches sound for each that is written;
`width`, how far what sounds is spread between the speakers, as two guitarists seldom stand in one place.

The limits are the 90th percentiles of windows of 37 train songs with a single guitar, set before looking at how they do
on two guitars: README.md has that."""
import numpy as np

from .match import LOW

OVERTONES = (0, 12, 19, 24)  # semitones above a note at which it is loud as well
LOUD, QUIET, RING, EARLY = 0.3, 0.15, 0.25, 0.08
EVERY = 4                    # `panned` has one frame for so many of match.spectrum


def panned(path):
    """Where each semitone sits between the speakers, -1 (left) to 1, as rows like match.spectrum's."""
    import librosa

    from .. import align
    y, _ = librosa.load(str(path), sr=align.SR, mono=False)
    y = np.stack([y, y]) if y.ndim == 1 else y
    left, right = (np.abs(librosa.cqt(c, sr=align.SR, hop_length=512 * EVERY, fmin=librosa.midi_to_hz(LOW), n_bins=72, tuning=0.0)) for c in y)
    return ((right - left) / (right + left + 1e-9)).astype(np.float16)


def written(tracks, fit, frames, fps, ups=(0,)):
    """(72 semitones, frames): where the tracks' notes sound, and `ups` semitones above them."""
    on = np.zeros((176, frames), bool)
    for t in tracks:
        for n in t.notes:
            i, j = max(int((float(fit(n.start)) - EARLY) * fps), 0), min(int((float(fit(n.end)) + RING) * fps) + 1, frames)
            if j > i:
                on[n.midi, i:j] = True
    out = np.zeros_like(on)
    for u in ups:
        out[u:] |= on[:len(on) - u]
    return out[LOW:LOW + 72]


def _peaks(q, loud):
    top, on = q.max(0, keepdims=True), np.zeros_like(q, bool)
    on[1:-1] = (q[1:-1] >= q[:-2]) & (q[1:-1] > q[2:])
    return on & (q > loud * top)


def signs(tab, track, spectrum, pan, fps, fit, start, end, without=()):
    """{"other", "crowd", "width"} between two of the tab's seconds. `without`: tracks to forget, to try the rule."""
    q, known = spectrum.astype(np.float32), [t for t in tab.tracks if any(t.tuning) and not any(t is w for w in without)]
    a, b = max(float(fit(start)), 0), float(fit(end))
    i, j = int(a * fps), min(int(b * fps), q.shape[1])
    if j - i < fps:
        return {"other": 1.0, "crowd": 99.0, "width": 1.0}
    told, s = written(known, fit, q.shape[1], fps, OVERTONES)[:, i:j], q[:, i:j]
    near = told.copy()  # a neighbour beside a told pitch that is as loud is a bend or a leak
    near[1:] |= told[:-1] & (s[:-1] > 0.5 * s[1:])
    near[:-1] |= told[1:] & (s[1:] > 0.5 * s[:-1])
    w = np.where(_peaks(s, LOUD) & (s > QUIET * np.percentile(s.max(0), 80)), s, 0)
    other = w[~near].sum() / max(w.sum(), 1e-9)
    q, pan = q[:, ::EVERY], pan.astype(np.float32)
    n, fps = min(q.shape[1], pan.shape[1]), fps / EVERY
    i, j = int(a * fps), min(int(b * fps), n)
    s, at = q[:, i:j], pan[:, i:j]
    on = _peaks(s, 0.2) & (s.max(0, keepdims=True) > QUIET * np.percentile(s.max(0), 80))
    own, w = written([track], fit, n, fps)[:, i:j], np.where(on, s, 0)
    middle = (w * at).sum() / max(w.sum(), 1e-9)
    return {"other": float(other), "crowd": float(on.sum() / max(own.sum(), 1)),
            "width": float(np.sqrt((w * (at - middle) ** 2).sum() / max(w.sum(), 1e-9)))}
