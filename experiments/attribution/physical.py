"""Rescore marginal attacks against independently placed neighboring strokes."""
from collections import Counter
import json

import numpy as np

from benchmark import run
from leadsheet.guitar import tab
from leadsheet.sound import pitch
from .replay import ROOT


def support(t, p, strings, played, shape):
    """Best competing place including the candidate, versus leaving the stroke unchanged."""
    fret = p - np.asarray(strings)
    valid = (fret >= 0) & (fret <= tab.MAX_FRET)
    if not valid.any():
        return 0.
    score = np.zeros(6)
    weight = 0.
    for n in played:
        dt, f = n["start"] - t, n["fret"]
        if abs(dt) <= .045 and n["pitch"] == p:
            continue
        same = np.arange(6) == n["string"]
        simultaneous = abs(dt) <= tab.GROUP_S
        # A ringing string is less binding than another simultaneous attack.
        ringing = dt < 0 and n["end"] > t + .06
        occupied = simultaneous or (ringing and n["pitch"] != p)
        w = n["conf"] / (1 + 6 * abs(dt))
        jump = np.where((fret == 0) | (f == 0), 0, np.maximum(abs(fret - f) - tab.REACH, 0))
        cost = np.minimum(jump / 3, 1.) + same * occupied * (1.5 if simultaneous else .45)
        if simultaneous:
            cost += .6 * (jump > 0)
        score += w * (.22 - cost)
        weight += w
    score /= max(weight, 1.)
    if shape:
        score += .32 * np.array([s == f for s, f in zip(shape, fret)])
    return score[valid].max()


def compete(t, p, strings, played, shape, confidence):
    """Reassign the entire simultaneous stroke, with and without the candidate."""
    stroke = [n for n in played if abs(n["start"] - t) <= tab.GROUP_S and n["pitch"] != p]
    if not stroke:
        return 0.
    pitches = [n["pitch"] for n in stroke] + [p]
    frets = np.array(pitches)[:, None] - strings
    valid = (frets >= 0) & (frets <= tab.MAX_FRET)
    if not valid[-1].any():
        return 0.
    worth = np.array([n["conf"] for n in stroke] + [confidence])[:, None] * valid
    for i, n in enumerate(stroke):
        worth[i, n["string"]] *= 1.15
    for n in played:
        dt = n["start"] - t
        if abs(dt) <= tab.GROUP_S:
            continue
        if dt < 0 and n["end"] > t + .06:
            worth[:, n["string"]] *= np.where(np.array(pitches) == n["pitch"], 1., .85)
        if n["fret"]:
            shift = (frets > 0) & (abs(frets - n["fret"]) > tab.REACH)
            worth *= 1 - .16 * shift * n["conf"] / (1 + 6 * abs(dt))
    if shape:
        worth *= 1 + .2 * (frets == np.array([f if f is not None else -1 for f in shape]))

    def value(n):
        return sum(worth[i, j] for i, j in tab._in_one_hand(worth[:n], frets[:n]))

    return (value(len(pitches)) - value(len(stroke))) / confidence - .9


def revise(song, raw, q, diagram, complete=False):
    first = json.loads((ROOT / "first" / (song.id + ".json")).read_text())
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    played, strings = first["notes"], first["strings"]
    at = np.array([n["start"] for n in played])
    beats = np.array([a for a, b, shape in first["shapes"]])
    hits = Counter(tuple(sorted(played[i]["pitch"] for i in stroke)) for stroke in tab.groups(played))
    out = q.copy()
    for i in np.flatnonzero((q > .14) & (q < .55)):
        t, p = raw[i]["start"] / speed, raw[i]["pitch"]
        a, b = np.searchsorted(at, [t - .38, t + .32])
        local = played[a:b]
        chord = {n["pitch"] for n in local if abs(n["start"] - t) <= tab.GROUP_S}
        j = np.searchsorted(beats, t + .04, side="right") - 1
        shape = None
        if diagram and j >= 0 and first["shapes"][j][1] > t:
            shape = first["shapes"][j][2]
        s = compete(t, p, strings, local, shape, q[i]) if complete else support(t, p, strings, local, shape)
        if chord - {p} and hits[tuple(sorted(chord | {p}))] >= 3:
            s += .2
        out[i] = q[i] * np.exp(.5 * s)
    return out
