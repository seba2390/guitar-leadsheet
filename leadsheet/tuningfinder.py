"""Finds the guitar's tuning and capo from what is heard.

A guitar gives them away: nothing sounds below its lowest string, guitarists play in the chords that lie
well under the hand, distorted guitars are rather tuned down and clean ones have a capo, and a band that
tunes down has a bass that goes lower too. How often each of these goes with each tuning is counted in
songs whose tab says the tuning (benchmark/train_tuning.py). A song seldom settles it alone, so a guitar
counts as standard unless something else is likely enough.

A recording can't tell a guitar tuned down with a capo from one that isn't. What is found is what the open
strings sound; a guitar that sounds higher than standard is said to have a capo.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .chords import THIRD
from .tuning import STANDARD, Guitar

WEIGHTS = Path(__file__).with_name("data") / "tuning.json"
LOWEST, HIGHEST = -5, 7                    # semitones that all strings may be moved, by tuning down or a capo
KINDS = ("standard", "drop")               # "drop": the lowest string two semitones lower than the rest
GUITARS = [(kind, by, Guitar(tuple(p + by - 2 * (kind == "drop" and k == 0) for k, p in enumerate(STANDARD)), max(by, 0)))
           for kind in KINDS for by in range(LOWEST, HIGHEST + 1)]
OPEN = np.array([g.open[0] for _, _, g in GUITARS])
BY = np.array([by for _, by, _ in GUITARS])
BASS = np.minimum(OPEN, OPEN - BY) - 12    # the lowest string of its band's bass: a capo doesn't change that
STYLE = np.array([3 if kind == "drop" else 0 if by < 0 else 1 if by == 0 else 2 for kind, by, _ in GUITARS])
SHARES = (0.02, 0.15)                      # of the notes near it that a note must have to count as the lowest
BELOW, ABOVE = 5, 8                        # semitones from the lowest string that are told apart
CLEAN, DISTORTED = 0.15, 0.6               # the shares of distorted notes that part three styles
FEW = 40                                   # fewer notes than this say nothing
SURE = 0.4                                 # how likely another tuning than standard must be


def lowest(pitches, share):
    """The lowest pitch that is played for real, None if there is none."""
    if len(pitches) < FEW:
        return None
    count = np.bincount(np.clip(pitches, 0, 127), minlength=140)
    for p in range(20, 60):
        near = count[p:p + 7].sum()
        if count[p] >= max(3, share * near) and near >= 0.02 * count.sum():
            return p


def clues(second, segments):
    """What a song says. `second`: MuScriptor's notes, each with "pitch", "guitar" and "distorted";
    `segments`: the chords."""
    guitar = [n for n in second if n["guitar"]]
    pitches = [n["pitch"] for n in guitar]
    chords = np.zeros((12, 2))
    for s in segments:
        chords[s["root"], int(THIRD.get(s["quality"]) == "min")] += s["end"] - s["start"]
    return {"lowest": [lowest(pitches, share) for share in SHARES],
            "bass": lowest([n["pitch"] for n in second if not n["guitar"] and n["pitch"] < 48], SHARES[0]),
            "chords": chords / max(chords.sum(), 1e-9),
            "style": int(np.digitize(np.mean([n["distorted"] for n in guitar]), (CLEAN, DISTORTED))) if len(guitar) >= FEW else None}


def away(pitch, strings=OPEN):
    """The column of the tables for a pitch, against each guitar's lowest string."""
    return np.clip(pitch - strings, -BELOW, ABOVE) + BELOW


def terms(song, tables):
    """(guitars, what is known): the log of how well each clue goes with each guitar; 0 for what isn't heard."""
    out = np.zeros((len(GUITARS), 6))
    out[:, 0] = tables["common"]
    for k, p in enumerate(song["lowest"]):
        if p is not None:
            out[:, 1 + k] = tables["lowest"][k][away(p)]
    out[:, 3] = [(np.roll(song["chords"], -by, 0) * tables["chords"]).sum() for by in BY]
    if song["style"] is not None:
        out[:, 4] = tables["style"][STYLE, song["style"]]
    if song["bass"] is not None:
        out[:, 5] = tables["bass"][away(song["bass"], BASS)]
    return out


@lru_cache(maxsize=6)
def _tables(path):
    return {k: np.array(v) for k, v in json.loads(Path(path).read_text()).items()}


def chances(song, tables):
    s = terms(song, tables) @ tables["weights"]
    p = np.exp(s - s.max())
    return p / p.sum()


def find(second, segments, path=None):
    """The Guitar. `second` None: without a listener that tells a guitar from a bass there is no telling."""
    if not second:
        return Guitar()
    p = chances(clues(second, segments), _tables(path or WEIGHTS))
    best = int(p.argmax())
    return GUITARS[best][2] if p[best] > SURE else Guitar()
