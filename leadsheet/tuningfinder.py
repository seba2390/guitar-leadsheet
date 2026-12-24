"""Finds the guitar's tuning and capo from what is heard.

A guitar gives them away: nothing sounds below its lowest string, some pitches are open strings and are
played far more than others, and guitarists play in the chords that lie well under the hand. A small
network learned how that sounds from thousands of tabs of the SynthTab collection, moved up and down at
random and with other players' and false notes put in as a listener hears them, and then from the tuning
songs (benchmark/train_tuning.py). A song seldom settles it alone, so what is usual counts too.

A recording can't tell a guitar tuned down with a capo from one that isn't. What is found is what the open
strings sound; a guitar that sounds higher than standard is said to have a capo.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import erf

from .chords import THIRD
from .tuning import STANDARD, Guitar

WEIGHTS = Path(__file__).with_name("data") / "tuning.npz"
LOWEST, HIGHEST = -5, 7                    # semitones that all strings may be moved, by tuning down or a capo
KINDS = ("standard", "drop")               # "drop": the lowest string two semitones lower than the rest
GUITARS = [(kind, by, Guitar(tuple(p + by - 2 * (kind == "drop" and k == 0) for k, p in enumerate(STANDARD)), max(by, 0)))
           for kind in KINDS for by in range(LOWEST, HIGHEST + 1)]
# how usual each is: standard tuning first, then half a step down, and capos up to the fifth fret
USUAL = np.outer([0.85, 0.12], [.01, .02, .04, .08, .2, .4, .03, .08, .06, .03, .03, .01, .01]).ravel()
SAYS = 0.45                                # what the network counts against that
SURE = (0.1, 0.3, 0.5, 0.7)                # the notes are counted at each of these chances of being the guitar's
LOW, PITCHES = 24, 72                      # C1 up
FEW = 40                                   # fewer notes than this say nothing


def pitches(notes):
    """How often and how long each pitch sounds among the notes that are as sure as each of SURE:
    (2 x len(SURE)) x PITCHES. `notes`: rows of start, end, pitch, chance."""
    p = notes[:, 2].astype(int) - LOW
    inside = (p >= 0) & (p < PITCHES)
    notes, p, out = notes[inside], p[inside], []
    for sure in SURE:
        k = notes[:, 3] > sure
        long = np.minimum(notes[k, 1] - notes[k, 0], 2)
        out += [np.bincount(p[k], minlength=PITCHES) / max(k.sum(), 1), np.bincount(p[k], long, PITCHES) / max(long.sum(), 1e-6)]
    return np.array(out, np.float32)


def kinds(segments):
    """How long each root sounds with a major, a minor and no third: 12 x 3."""
    out = np.zeros((12, 3), np.float32)
    for s in segments:
        out[s["root"], {"maj": 0, "min": 1}.get(THIRD.get(s["quality"]), 2)] += s["end"] - s["start"]
    return out / max(out.sum(), 1e-6)


@lru_cache(maxsize=6)
def load(path=WEIGHTS):
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) for k in z.files}


def chances(heard, chords, net):
    """How likely each of GUITARS is."""
    x = np.sqrt(np.concatenate([heard.ravel(), chords.ravel()]))
    layers = len(net) // 2
    for k in range(layers):
        x = net[f"w{k}"] @ x + net[f"b{k}"]
        if k < layers - 1:
            x = 0.5 * x * (1 + erf(x / np.sqrt(2)))
    s = SAYS * (x - np.logaddexp.reduce(x)) + np.log(USUAL)
    return np.exp(s - np.logaddexp.reduce(s))


def find(notes, segments, path=None):
    """The Guitar. `notes`: every note heard, with "conf", its chance of being the guitar's; `segments`: the chords."""
    if len(notes) < FEW:
        return Guitar()
    rows = np.array([(n["start"], n["end"], n["pitch"], n["conf"]) for n in notes])
    return GUITARS[int(chances(pitches(rows), kinds(segments), load(path or WEIGHTS)).argmax())][2]
