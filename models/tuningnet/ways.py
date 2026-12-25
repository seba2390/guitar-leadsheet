"""Every way a guitar may be tuned that is considered: those of today's finder, and rarer ones that guitarists use."""
import numpy as np

from leadsheet.guitar import tuningfinder
from leadsheet.guitar.tuning import STANDARD

# semitones from standard, and the key each is made for (None: any)
RARE = {"open C": ((-4, -2, -2, 0, 1, 0), 0), "C G D G B E": ((-4, -2, 0, 0, 0, 0), None), "C G D G B D": ((-4, -2, 0, 0, 0, -2), 7),
        "open G minor": ((-2, -2, 0, 0, -1, -2), 7), "open D minor": ((-2, 0, 0, -2, -2, -2), 2), "low C": ((-4, 0, 0, 0, 0, 0), None),
        "E A D G B D": ((0, 0, 0, 0, 0, -2), None), "E A D G A D": ((0, 0, 0, 0, -2, -2), 9), "E G D G B E": ((0, -2, 0, 0, 0, 0), 7),
        "F A C G C E": ((1, 0, -2, 0, 1, 0), 5), "D A D G C E": ((-2, 0, 0, 0, 1, 0), None), "D A D A C# E": ((-2, 0, 0, 2, 2, 0), 2),
        "all fourths": ((0, 0, 0, 0, 1, 1), None), "Nashville": ((12, 12, 12, 12, 0, 0), None)}
HOMES = {"standard": None, "drop": None, "DADGAD": 2, "open D": 2, "open G": 7, "double drop": 2}
NAMES = [*tuningfinder.KINDS, *RARE]
STEPS = np.array([*tuningfinder.KINDS.values(), *(s for s, _ in RARE.values())])
HOME = [*(HOMES[k] for k in tuningfinder.KINDS), *(h for _, h in RARE.values())]
PLACES = range(-4, 4)                       # where the rare ones are looked for
RARELY = .004                               # how usual all of them are together
WAYS = np.array([g.open for _, _, g in tuningfinder.GUITARS] + [tuple(np.add(STANDARD, s) + by) for s, _ in RARE.values() for by in PLACES])
KNOWN = len(tuningfinder.GUITARS)
_near = np.exp(-abs(np.array(PLACES)) / 1.5)
USUAL = np.log(np.concatenate([tuningfinder.USUAL * (1 - RARELY), np.tile(_near / _near.sum(), len(RARE)) * RARELY / len(RARE)]))
APART = (WAYS[KNOWN:, None] != WAYS[None, :KNOWN]).sum(2)


def finder(known):
    """What today's finder would say of all of them: of a rare one, what it says of the most alike it knows, less how rare it is."""
    known = np.asarray(known)
    return np.r_[known, np.max(known - 1.5 * APART, 1) - 3]
