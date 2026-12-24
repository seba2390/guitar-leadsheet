"""Which of the notes that were heard belong in the tab.

Three listeners write down what they hear: the guitar network (`guitarnet`), Dettato (the whole band) and,
where it is installed, MuScriptor. Each is asked for its faintest guesses too. Every note then gets a chance
of being one that a transcriber would write: from how clearly each listener hears it, its octaves and
fifths, what else starts with it, where it falls in the beat, and how the same place sounds in the other
verses. Many small decision trees learned that from tabs lined up with their recordings
(benchmark/train_notes.py); they are evaluated here without scikit-learn.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter1d

from . import chords, dettato, guitarnet
from .ensemble import _Heard

WEIGHTS = Path(__file__).with_name("data") / "notes.npz"
KEEP = 0.28                       # how likely a note must be
HINT = 0.08                       # ... to say something of the tuning and the shapes, though it isn't written
FAINT, FAINTER = 0.04, 0.08       # from where on the guitar network's and Dettato's guesses are looked at
FAR = 0.3                         # seconds: a note further away counts as this far
TOGETHER = 0.06                   # seconds between notes of one stroke
VERSES = 8                        # places like this one that are looked up
OCTAVES = (-24, -19, -12, -7, 7, 12, 19, 24)


def candidates(net, second, band):
    """Every note anyone heard, once, by start: the guitar network's version first, then MuScriptor's, then
    Dettato's. "by" says whose it is (0, 1, 2)."""
    out = []
    for by, notes in enumerate((net, second or [], band)):
        heard = _Heard(out)
        out += [{**n, "by": by} for n in notes if n not in heard]
    return sorted(out, key=lambda n: (n["start"], n["pitch"]))


class _Map:
    """A network's output, frames x 88 notes from A0, looked up by time and pitch. Outside of it is silence."""

    def __init__(self, x, fps):
        self.x, self.fps, self.wide, self.sums = x, fps, {}, None

    def most(self, times, pitches, reach):
        """The most within `reach` frames."""
        if reach not in self.wide:
            self.wide[reach] = maximum_filter1d(self.x, 2 * reach + 1, axis=0, mode="constant")
        t, k = np.rint(times * self.fps).astype(int), pitches - 21
        ok = (t >= 0) & (t < len(self.x)) & (k >= 0) & (k < 88)
        return np.where(ok, self.wide[reach][t.clip(0, len(self.x) - 1), k.clip(0, 87)], 0.0)

    def mean(self, starts, ends):
        """The mean of every note from each start to each end, in frames: (starts x 88)."""
        if self.sums is None:
            self.sums = np.vstack([np.zeros((1, self.x.shape[1])), np.cumsum(self.x, 0, dtype=np.float64)])
        a, b = np.clip(starts, 0, len(self.x)), np.clip(ends, 0, len(self.x))
        return (self.sums[b] - self.sums[np.minimum(a, b)]) / np.maximum(b - a, 1)[:, None]


def _nearest(notes):
    """A function that gives how many seconds from each time the nearest of `notes` of that pitch starts."""
    apart = 1e5  # seconds between one pitch and the next, on one line
    line = np.sort([n["pitch"] * apart + n["start"] for n in notes])
    line = np.concatenate([[-apart], line, [1e3 * apart]])

    def away(times, pitches):
        x = pitches * apart + times
        i = np.searchsorted(line, x)
        return np.minimum(np.minimum(x - line[i - 1], line[np.minimum(i, len(line) - 1)] - x), FAR)
    return away


def clues(notes, net, heard, second, band, beats, places):
    """A row of numbers for each of `notes` (`candidates`). `net`: guitarnet.predict's; `heard`: dettato.predict's;
    `second`, `band`: MuScriptor's and Dettato's notes; `beats`: their times, `places`: where each is in its bar."""
    second = second or []
    start, end, amp, by = (np.array([n[k] for n in notes], float) for k in ("start", "end", "amp", "by"))
    pitch = np.array([n["pitch"] for n in notes])
    sure = np.array([n.get("conf", 0.0) if n["by"] == 0 else 0.0 for n in notes])
    onset, frame = _Map(net["onset"], guitarnet.FPS), _Map(net["frame"], guitarnet.FPS)
    band_first = _Map(heard["onset"], dettato.FPS)
    band_onset = _Map(np.maximum(heard["onset"], heard["onset2"]), dettato.FPS)
    band_frame = _Map(heard["frame"], dettato.FPS)
    guitars = [n for n in second if n["guitar"]]
    on_guitar, on_any, in_band = _nearest(guitars), _nearest(second), _nearest(band)

    # where it falls in the beat, and how the same place in the beats that sound like this one is
    beats, places = np.asarray(beats, float), np.asarray(places, float)
    beat = float(np.median(np.diff(beats)))
    bounds = np.append(beats, beats[-1] + beat)
    at = np.clip(np.searchsorted(beats, start + 0.03) - 1, 0, len(beats) - 2)
    part = np.clip((start - beats[at]) / np.maximum(beats[at + 1] - beats[at], 0.1), 0, 1)
    frames = (bounds * guitarnet.FPS).astype(int)
    look = frame.mean(frames[:-1], np.maximum(frames[1:], frames[:-1] + 1))
    look = look @ np.eye(12)[np.arange(21, 109) % 12]
    alike = chords.repeats(look, 8, VERSES, 0.3, 6)
    twins = np.argsort(-alike, 1)[:, :VERSES]
    weight = np.take_along_axis(alike, twins, 1)[at]
    when = bounds[twins][at] + part[:, None] * np.diff(bounds)[twins][at]
    any_twin = weight.sum(1) > 0

    def verses(of, reach):
        x = of.most(when, pitch[:, None], reach) * (weight > 0)
        return np.where(any_twin, (x * weight).sum(1) / np.maximum(weight.sum(1), 1e-9), -1), np.where(any_twin, x.max(1), -1)

    # the notes struck with it, and the last and next of its pitch
    a, b = np.searchsorted(start, start - TOGETHER), np.searchsorted(start, start + TOGETHER)
    stroke = np.array([(j - i, (pitch[i:j] < p).sum(), (pitch[i:j] > p).sum(), p - pitch[i:j].min(), pitch[i:j].max() - p)
                       for i, j, p in zip(a, b, pitch)])
    order = np.lexsort((start, pitch))
    same = np.diff(pitch[order], prepend=-1) == 0
    since, before = np.full(len(notes), 5.0), np.zeros(len(notes))
    since[order[same]] = np.minimum(np.diff(start[order], prepend=0)[same], 5)
    before[order[same]] = np.roll(sure[order], 1)[same]
    until = np.full(len(notes), 5.0)
    until[order[:-1][same[1:]]] = since[order[1:][same[1:]]]

    frame_at = np.rint(start * guitarnet.FPS).astype(int)
    own = lambda x: np.take_along_axis(x, (pitch - 21).clip(0, 87)[:, None], 1)[:, 0]
    around = frame.mean(frame_at - 100, frame_at + 100) @ np.eye(12)[np.arange(21, 109) % 12]
    around /= np.maximum(around.sum(1, keepdims=True), 1e-6)
    loudest, loudest_band = (_Map(m.x.max(1, keepdims=True), m.fps) for m in (onset, band_onset))
    band_at = (start * dettato.FPS).astype(int)
    whole = lambda x: np.full(len(notes), float(x))
    rows = [sure, amp, end - start, pitch, by, onset.most(start, pitch, 6), frame.most(start, pitch, 3),
            own(frame.mean(frame_at - 12, frame_at - 3)), own(frame.mean(frame_at + 3, frame_at + 15)),
            *(onset.most(start, pitch + d, 5) for d in (*OCTAVES, -1, 1)), *(frame.most(start, pitch + d, 3) for d in (-24, -19, -12, 12)),
            *(on_guitar(start, pitch + d) for d in (0, -12, 12)), *(on_any(start, pitch + d) for d in (0, -12, -19)),
            *(in_band(start, pitch + d) for d in (0, -12, 12)),
            band_onset.most(start, pitch, 2), band_onset.most(start, pitch, 4), band_first.most(start, pitch, 2),
            band_frame.most(start, pitch, 1), band_frame.most(start - 0.12, pitch, 2), band_frame.most(start + 0.15, pitch, 3),
            *(band_onset.most(start, pitch + d, 3) for d in OCTAVES), *(band_frame.most(start + 0.05, pitch + d, 2) for d in (-12, 12)),
            since, before, until, part, np.abs(part * 4 - np.rint(part * 4)), np.abs(part * 3 - np.rint(part * 3)), places[at], whole(beat),
            *stroke.T, *verses(onset, 4), verses(band_onset, 3)[0], (weight > 0).sum(1), around[np.arange(len(notes)), pitch % 12], around.max(1),
            whole(np.mean([n["distorted"] for n in guitars]) if guitars else 0), whole(len(guitars) / max(len(second), 1)),
            loudest.mean(frame_at - 100, frame_at + 100)[:, 0], loudest_band.mean(band_at - 50, band_at + 50)[:, 0]]
    return np.stack(rows, 1).astype(np.float32)


@lru_cache(maxsize=6)
def load(path=WEIGHTS):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


@njit(cache=True)
def _votes(x, roots, left, right, clue, threshold, value):
    out = np.zeros(len(x))
    for i in range(len(x)):
        for at in roots:
            while left[at] > 0:
                at = left[at] if x[i, clue[at]] <= threshold[at] else right[at]
            out[i] += value[at]
    return out


def chances(x, trees):
    """How likely each row is a note of the tab: the trees' votes, added up."""
    votes = _votes(x, *(trees[k] for k in ("roots", "left", "right", "clue", "threshold", "value")))
    return 1 / (1 + np.exp(-(trees["base"] + votes)))


def packed(model, names=("roots", "left", "right", "clue", "threshold", "value")):
    """scikit-learn's gradient-boosted trees as the arrays that `chances` reads: every node of every tree in
    one row, with where its children are; a leaf's is 0."""
    parts, size = {k: [] for k in names}, 0
    for (tree,) in model._predictors:
        node, inner = tree.nodes, ~tree.nodes["is_leaf"].astype(bool)
        parts["roots"].append([size])
        parts["left"].append(np.where(inner, node["left"] + size, 0))
        parts["right"].append(np.where(inner, node["right"] + size, 0))
        parts["clue"].append(np.where(inner, node["feature_idx"], 0))
        parts["threshold"].append(np.where(inner, node["num_threshold"], 0))
        parts["value"].append(np.where(inner, 0, node["value"]))
        size += len(node)
    kinds = {"roots": np.int32, "left": np.int32, "right": np.int32, "clue": np.int16, "threshold": np.float32, "value": np.float32}
    return {**{k: np.concatenate(v).astype(kinds[k]) for k, v in parts.items()}, "base": np.float32(model._baseline_prediction.ravel()[0])}


def heard_by_all(net, heard, second):
    """(the candidates, Dettato's notes)"""
    band = dettato.notes(heard, FAINTER)
    return candidates(guitarnet.notes(net, FAINT), second, band), band


def choose(net, heard, second, beats, places, path=None, keep=KEEP):
    """The notes of the tab: [{"start", "end", "pitch", "amp", "conf"}], by start."""
    notes, band = heard_by_all(net, heard, second)
    if not notes or len(beats) < 3:
        return notes
    p = chances(clues(notes, net, heard, second, band, beats, places), load(path or WEIGHTS))
    return [{**{k: n[k] for k in ("start", "end", "pitch", "amp")}, "conf": float(q)} for n, q in zip(notes, p) if q > keep]
