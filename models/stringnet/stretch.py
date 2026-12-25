"""Learn the usual overtone stretch of each string from the train songs."""
import numpy as np

from leadsheet.guitar.stretch import KEPT, profiles, fits
from . import data

USUAL = data.FOLDER / "stretch.npz"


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
