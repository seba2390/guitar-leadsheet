"""The key, from how a song's chords sit in each of the 24 keys.

Every key is described by a few clues (how much of the song its chords cover, cadences, the chord that
phrases start and end on, madmom's key network, the notes heard), each with one weight, learned from
songs whose key is known (benchmark/train_key.py).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import chords

WEIGHTS = Path(__file__).parent / "data" / "key.json"
SCALE = ((0, "maj"), (2, "min"), (4, "min"), (5, "maj"), (7, "maj"), (9, "min"), (11, "min"))  # the chords of a major scale
# how much each note is at home in a key (Krumhansl & Kessler, 1982)
HOME = {"maj": [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
        "min": [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]}


def clues(segments, key_probs, notes):
    """(24, clues): the major keys from C on, then the minor ones. `segments`: the engine's chords, with
    "bar" and "beat_in_bar"; `key_probs`: madmom's; `notes`: how much each of 88 notes from A0 is heard."""
    total = sum(s["beats"] for s in segments) or 1
    song = [(s["root"], chords.THIRD.get(s["quality"]), s["beats"] / total) for s in segments]
    share = {}
    for root, third, d in song:
        share[root, third] = share.get((root, third), 0) + d
    of = lambda root, *thirds: sum(share.get((root % 12, t), 0) for t in thirds)
    starts = [[i for i, s in enumerate(segments) if s["beat_in_bar"] == 1 and (s["bar"] - 1) % n == 0] for n in (4, 8)]
    net = np.asarray(key_probs, float).ravel()  # its keys start at A
    net = np.concatenate([np.roll(net[:12], -3), np.roll(net[12:], -3)])
    heard = np.bincount(np.arange(21, 109) % 12, notes, 12)
    rows = []
    for k in range(24):
        tonic, third = k % 12, "maj" if k < 12 else "min"
        scale = tonic if k < 12 else (tonic + 3) % 12
        home = [root == tonic and t in (third, None) for root, t, _ in song]
        into = lambda steps, hard: sum(min(d, 8 / total) for (a, t, _), (_, _, d), h in zip(song, song[1:], home[1:])
                                       if h and (a - tonic) % 12 in steps and not (hard and t == "min"))
        rows.append([
            sum(of(scale + a, t, None) for a, t in SCALE),
            of(tonic, third, None), np.sqrt(of(tonic, third, None)), of(tonic, "min" if k < 12 else "maj"),
            of(tonic + 7, "maj"), of(tonic + 7, "min"), of(tonic + 5, "maj"), of(tonic + 5, "min"),
            of(tonic + 10, "maj"), of(tonic + 8, "maj"), of(tonic + 9, "min") if k < 12 else of(tonic + 3, "maj"),
            of(tonic + 2, "min", None), into((7,), True), into((5, 10), False),
            *(sum(home[i] for i in at) / max(len(at), 1) for at in starts),
            float(bool(home) and home[0]), float(bool(home) and home[-1]),
            float(bool(segments) and segments[-1]["bass"] == tonic),
            np.log(net[k] + 1e-3), np.log(net[scale] + net[12 + (scale + 9) % 12] + 1e-3),
            np.corrcoef(np.roll(heard, -tonic), HOME[third])[0, 1] if heard.std() > 0 else 0.0,
            float(k < 12)])
    return np.array(rows, float)


@lru_cache(maxsize=6)
def _weights(path):
    return np.array(json.loads(Path(path).read_text())["weights"])


def find(segments, key_probs, notes, path=None):
    """(tonic, "major" or "minor")."""
    k = int(np.argmax(clues(segments, key_probs, notes) @ _weights(path or WEIGHTS)))
    return k % 12, "major" if k < 12 else "minor"
