"""The tunings to practise: those of leadsheet.guitar.tuningnet, and the key each is made for (None: any)."""
import numpy as np

from benchmark import catalog
from leadsheet.guitar import tuningfinder
from leadsheet.guitar.tuningnet import KNOWN, PLACES, RARE, USUAL, WAYS, finder  # noqa: F401 (the others take them from here)
from ..common.folds import fold

HOMES = {"DADGAD": 2, "open D": 2, "open G": 7, "double drop": 2, "open C": 0, "C G D G B D": 7, "open G minor": 7, "open D minor": 2,
         "E A D G A D": 9, "E G D G B E": 7, "F A C G C E": 5, "D A D A C# E": 2}
NAMES = [*tuningfinder.KINDS, *RARE]
STEPS = np.array([*tuningfinder.KINDS.values(), *RARE.values()])
HOME = [HOMES.get(name) for name in NAMES]


def unseen(artist, data=catalog.DATA):
    """The listener and the weights that were not learned from this artist."""
    return data / f"tuningnet-fold{fold(artist)}.pt"
