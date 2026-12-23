"""Notes that two transcribers agree on.

The guitar network (guitarnet) is good at clean guitar and all but deaf to distortion; MuScriptor
hears the whole recording, is good at distortion, and now and then takes a guitar for a piano.
Together they make up for each other:

* what the network is sure of stays;
* what it thinks it hears stays if MuScriptor hears it too, on whatever instrument;
* what it hears faintly stays if MuScriptor hears it on a guitar;
* where the guitars are mostly distorted, all that MuScriptor hears is added.
"""
import numpy as np

SAME = 0.05       # seconds between two starts of one note
DISTORTED = 0.5   # share of MuScriptor's guitar notes from which a song counts as distorted
SURE, LIKELY, FAINT = 0.5, 0.25, 0.08  # the network's onset probabilities for the three lists


class _Heard:
    """Looks up whether a note of this pitch starts here in a list of notes."""

    def __init__(self, notes):
        self.at = {}
        for n in notes:
            self.at.setdefault(n["pitch"], []).append(n["start"])
        self.at = {p: np.sort(t) for p, t in self.at.items()}

    def __contains__(self, note):
        t = self.at.get(note["pitch"])
        if t is None:
            return False
        i = int(np.searchsorted(t, note["start"]))
        return any(abs(t[j] - note["start"]) <= SAME for j in (i - 1, i) if 0 <= j < len(t))


def _with(notes, more):
    heard = _Heard(notes)
    return notes + [n for n in more if n not in heard]


def merge(sure, likely, faint, second):
    """One list of notes, by start. `sure`, `likely` and `faint`: the guitar network's, at ever lower
    thresholds. `second`: MuScriptor's notes, each with "guitar" and "distorted" (bool). A note is
    {"start", "end", "pitch", ...}; the network's own version of a note is kept over
    MuScriptor's, as it has the better ending."""
    guitar = [n for n in second if n["guitar"]]
    anything, on_guitar = _Heard(second), _Heard(guitar)
    notes = _with(sure, [n for n in likely if n in anything])
    notes = _with(notes, [n for n in faint if n in on_guitar])
    if guitar and np.mean([n["distorted"] for n in guitar]) > DISTORTED:
        notes = _with(notes, guitar)
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))
