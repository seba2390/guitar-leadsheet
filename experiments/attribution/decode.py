"""Consume held-out predictions only. Harmony keeps the unfiltered band evidence."""
import numpy as np
from scipy.special import log_softmax, softmax

from leadsheet.notes import notechooser as chooser
from models.common.folds import fold
from .replay import ROOT


def predictions(song, name, raw):
    with np.load(ROOT / name / (song.id + ".npz")) as z:
        if (int(z["fold"]) != fold(song.artist) or
                not np.array_equal(z["p"], [n["pitch"] for n in raw]) or
                not np.array_equal(z["t"], [n["start"] for n in raw])):
            raise ValueError("Changed candidate pool or fold")
        with np.load(ROOT / "real" / (song.id + ".npz")) as data:
            if z["token"] != data["token"]:
                raise ValueError("Stale prediction")
        return z["logits"]


def rerank(song, mode, raw):
    name, *options = mode.split("+")
    if name == "fusion":
        from experiments.discovery.fusion import selection
        return selection(song, options[0], raw), None
    if name in ("timbre", "habit"):
        from .consensus import positions
        return raw, positions(song, raw, name == "timbre")
    original = np.array([n["conf"] for n in raw])
    q = original.copy()
    pred = None
    if name != "hand":
        pred = predictions(song, name, raw)
        _, other, main = softmax(pred[:, :3], axis=1).T
        # Preserve accompaniment for harmony; some credit in TAB for ambiguous ownership.
        q = .55 * original + .45 * (main + .35 * other)
        if "filter" in options:
            q = np.minimum(q, original)
        if "recover" in options:
            q = np.maximum(q, original)
        if "place" in options:
            q = original
        if "swap" in options:
            from .consensus import swap
            q = swap(raw, pred)
    if name == "hand" or "hand" in options or "stroke" in options:
        from .physical import revise
        q = revise(song, raw, q, "diagram" in options, "stroke" in options)
    out = [dict(n, conf=float(value)) for n, value in zip(raw, q)]
    if "strings" in options or "place" in options:
        return out, log_softmax(pred[q > chooser.KEEP, 3:9], axis=1)
    return out, None


def adjust(notes, costs, prediction):
    if len(notes) != len(prediction):
        raise ValueError("Changed kept notes")
    return costs - .5 * prediction
