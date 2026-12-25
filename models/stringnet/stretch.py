"""How far a note's overtones are stretched, measured without a network, against the other notes of the song.

A string's n-th overtone lies sqrt(1 + B n^2) too high. B is the string's own: along the neck it only grows by the fret, so moved
back to the open string it is the same for all notes of a string. The network guesses first which string each note is on; from the
notes it is surest of, each string gets a profile, and a note is then compared with the profiles of the strings that could play it."""
import numpy as np

from . import clips, data

STEPS, KEPT = 28, 16                        # amounts of stretch tried, and those an open string can have
AMOUNTS = 6e-6 * 2 ** (np.arange(STEPS) / 3)  # B
OFF = np.arange(-16, 17, 4.0)               # cents the note may be out of tune besides
USUAL = data.FOLDER / "stretch.npz"         # the average profiles of the strings, for songs that say little themselves
TRUST = 6                                   # how many notes that average counts for


def curves(picture, overlap):
    """notes x STEPS: how much of each picture (the longer look, overtones x cents) lies where such a stretch would put it"""
    n = np.arange(1, clips.OVERTONES + 1)
    top = picture.max(2, keepdims=True)
    there = np.exp((picture - top) * clips.FLOOR / 6) * np.clip(top - 0.25, 0, 0.5) * (1 - np.clip(overlap, 0, 1))
    cents, best = 600 * np.log2(1 + AMOUNTS[:, None] * n ** 2), np.full((len(picture), STEPS), -1.0, np.float32)
    last = len(clips.CENTS) - 1
    for off in OFF:
        x = (cents + off - clips.CENTS[0]) / (clips.CENTS[1] - clips.CENTS[0])
        i = np.floor(x).astype(int)
        inside, part, i = (i >= 0) & (i < last), x - i, np.clip(i, 0, last - 1)
        on = (there[:, n - 1, i] * (1 - part) + there[:, n - 1, i + 1] * part) * inside + there.mean(2)[:, None, :] * ~inside
        best = np.maximum(best, on.sum(2))
    return best / (np.clip(top[..., 0] - 0.25, 0, 0.5).sum(1)[:, None] + 0.3)


def profiles(d):
    """(notes x 6 x KEPT: a note's curve as it would be on each open string, how sharp the curve is, strings that can play it)"""
    x = np.concatenate([curves(d["P"][i:i + 4000, 7].astype(np.float32), d["O"][i:i + 4000].astype(np.float32)) for i in range(0, len(d["pitch"]), 4000)])
    sharp = x.max(1) - x.mean(1)
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 0.02)
    fret = d["pitch"][:, None] - d["opens"]
    can, out = (fret >= 0) & (fret <= 22), np.zeros((len(x), 6, KEPT), np.float32)
    for s in range(6):
        at = np.arange(KEPT)[None] + np.clip(fret[:, s], 0, 22)[:, None] * 0.5  # a fret stretches 2 ** (1/6) more, a step 2 ** (1/3)
        i = np.minimum(at.astype(int), STEPS - 2)
        part = np.clip(at - i, 0, 1)
        out[:, s] = (np.take_along_axis(x, i, 1) * (1 - part) + np.take_along_axis(x, i + 1, 1) * part) * can[:, s, None]
    return out, sharp, can


def usual(songs):
    """Keeps the average profiles of notes on a string and not on it, over [(a song's notes, the network's guess)]."""
    total = np.zeros((2, 6, KEPT))
    count = np.zeros((2, 6))
    for d, guess in songs:
        x, sharp, can = profiles(d)
        for k, weight in enumerate((guess, 1 - guess)):
            weight = weight * can * sharp[:, None]
            total[k] += (weight[:, :, None] * x).sum(0)
            count[k] += weight.sum(0)
    np.savez(USUAL, usual=total / count[:, :, None])


def fits(d, guess):
    """(notes x 6: how much better each note goes with the song's other notes on that string than with those that aren't, how
    sharp its curve is). `guess`: how likely the network finds each string."""
    x, sharp, can = profiles(d)
    with np.load(USUAL) as f:
        usually = f["usual"]
    out = 0
    for sign, weight, base in ((1, guess, usually[0]), (-1, 1 - guess, usually[1])):
        weight = weight * can * sharp[:, None]
        rest = (weight[:, :, None] * x).sum(0)[None] - weight[:, :, None] * x + TRUST * base  # the song without this note
        out = out + sign * rest / ((weight.sum(0)[None] - weight)[:, :, None] + TRUST)
    return (out * x).sum(2) / 8 * can, sharp
