"""Rules about the tab against its recording. None asks the app's own networks what they hear: a song must not be
let in because the engine happens to do well on it."""
import numpy as np

from .. import align

PIECE = 10.0  # seconds
LOW = 28      # the lowest pitch looked at, E1
QUIET = 0.05  # of the loudest: what a note may be and still be heard
SURE = 0.4    # of a piece's notes: by chance about 0.36 are "heard", in a right one 0.73


def length(tab, sound):
    """Seconds the recording is longer than the tab; `sound` is (first, last) second in which it isn't silent."""
    return (sound[1] - sound[0]) - tab.duration


def jump(tab, fit):
    """The most seconds the tab has to leap within ten seconds to stay with the recording. Small when the two run side
    by side, however loosely; large where one has a verse, a bar or a solo that the other lacks."""
    last = max((n.end for t in tab.tracks for n in t.notes), default=0.0)
    at = np.arange(0.0, last, 0.1)
    off, k = fit(at) - fit.pace * at, int(PIECE * 10)
    return float(np.abs(off[k:] - off[:-k]).max()) if len(off) > k else 0.0


def spectrum(path):
    """How loud each semitone from LOW up is, a row each, and the frames per second."""
    import librosa
    y, _ = librosa.load(str(path), sr=align.SR, mono=True)
    q = np.abs(librosa.cqt(y, sr=align.SR, hop_length=512, fmin=librosa.midi_to_hz(LOW), n_bins=72,
                           tuning=librosa.estimate_tuning(y=y, sr=align.SR)))
    return q, align.SR / 512


def notes_heard(notes, spectrum, fps, fit, move=0.0):
    """For each note whether it sounds in the separated guitar when it should: louder than the semitones beside it,
    and not far below the loudest at that moment. `move`: look so many seconds away instead."""
    top = spectrum.shape[0] - 1
    when, row = np.array(fit(np.array([n.start for n in notes]))) + move, np.array([n.midi for n in notes]) - LOW
    frames = np.round((when[:, None] + np.linspace(0.03, 0.18, 7)) * fps).astype(int)
    ok = (row >= 1) & (row < top) & (frames[:, 0] >= 0) & (frames[:, -1] < spectrum.shape[1])
    frames = np.clip(frames, 0, spectrum.shape[1] - 1)
    level = lambda r: spectrum[np.clip(r, 0, top)[:, None], frames].mean(axis=1)
    own, beside = level(row), np.maximum(level(row - 1), level(row + 1))
    return ok & (own > beside) & (own > QUIET * spectrum[:, frames].max(axis=0).mean(axis=1))


def in_time(notes, right):
    """The share of the pieces of ten seconds, of those with eight notes or more, in which most of what can be heard of
    the guitar is where the tab has it. `right`: for each note whether it was heard."""
    piece = np.array([int(n.start // PIECE) for n in notes])
    shares = [right[piece == k].mean() for k in np.unique(piece) if (piece == k).sum() >= 8]
    return float((np.array(shares) >= SURE).mean()) if shares else 0.0
