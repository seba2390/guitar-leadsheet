"""Learn overtone stretch. Use computed instruments for a prior shared by all artist folds."""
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
    if not np.all(count > 0):
        raise ValueError("Need examples on and off every string for the stretch prior")
    np.savez(USUAL, usual=total / count[:, :, None])


if __name__ == "__main__":
    clips, labels = data.load("made")
    examples = dict(P=clips["P"].numpy(), O=clips["O"].numpy(), pitch=labels["pitch"], opens=labels["tuning"])
    usual([(examples, np.eye(6)[labels["string"].astype(int)])])
