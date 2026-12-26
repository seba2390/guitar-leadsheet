"""Use relative timbre within one pitch instead of calibrating between instruments."""
import json

import numpy as np
from scipy.special import softmax
import torch

from benchmark import run
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import pitch
from .identity import template
from .replay import ROOT


def swap(raw, pred):
    """Preserve each pitch's count. Move confidence between close calls only."""
    p = np.array([n["pitch"] for n in raw])
    q = np.array([n["conf"] for n in raw])
    chance = softmax(pred[:, :3], 1)[:, 2]
    out = q.copy()
    for midi in np.unique(p):
        ix = np.flatnonzero((p == midi) & (q > .15) & (q < .5))
        if len(ix) < 5 or not np.any(q[ix] > chooser.KEEP):
            continue
        order = np.argsort(q[ix] + .6 * chance[ix], kind="stable")
        out[ix[order]] = np.sort(q[ix])
    return out


def positions(song, raw, acoustic):
    first = json.loads((ROOT / "first" / (song.id + ".json")).read_text())
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    index = {(round(n["start"] * speed, 5), n["pitch"]): n for n in first["notes"]}
    keep = [i for i, n in enumerate(raw) if n["conf"] > chooser.KEEP]
    notes = [raw[i] for i in keep]
    with np.load(ROOT / "real" / (song.id + ".npz")) as z:
        if not np.array_equal(z["t"], [n["start"] for n in raw]):
            raise ValueError("Changed attack times")
        a = torch.tensor(z["audio"][keep], dtype=torch.float)
        z0 = template(a).numpy()
    p, t, conf = (np.array([n[k] for n in notes]) for k in ("pitch", "start", "conf"))
    strings = np.array([index.get((round(n["start"], 5), n["pitch"]), {}).get("string", -1) for n in notes])
    out = np.zeros((len(notes), 6))
    for midi in np.unique(p):
        ix = np.flatnonzero(p == midi)
        pool = ix[(strings[ix] >= 0) & (conf[ix] >= .5)]
        if len(pool) < 5:
            continue
        sim = z0[ix] @ z0[pool].T
        valid = (abs(t[ix, None] - t[pool]) >= 3.) & (sim < .985)
        w = valid * conf[pool]
        if acoustic:
            w *= np.exp(10 * (sim - .75))
        votes = w @ np.eye(6)[strings[pool]]
        out[ix] = votes / (votes.sum(1, keepdims=True) + 2)
    return 3 * out
