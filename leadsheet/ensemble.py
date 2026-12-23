"""Notes that several transcribers agree on.

The guitar network (guitarnet) is good at clean guitar and all but deaf to distortion; MuScriptor
is good at distortion, and now and then takes a guitar for a piano. Asked together, twice for
MuScriptor (the recording, and the guitar separated from it), they make up for each other:

* what the network is sure of stays;
* what it hears faintly stays if MuScriptor hears it too, and so does what MuScriptor hears both times;
* where the guitars are mostly distorted, all that MuScriptor hears in the recording is added.
"""
import numpy as np

SAME = 0.05       # seconds between two starts of one note
DISTORTED = 0.5   # share of MuScriptor's guitar notes from which a song counts as distorted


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


def merge(sure, faint, mix, stem):
    """One list of notes, by start. `sure` and `faint`: the guitar network's, at its usual threshold and
    at a low one. `mix` and `stem`: MuScriptor's guitar notes in the recording and in the separated
    guitar, each with "distorted" (bool). A note is {"start", "end", "pitch", ...}; the network's
    own version of a note is kept over MuScriptor's, as it has the better ending."""
    in_sure, in_mix, in_stem = _Heard(sure), _Heard(mix), _Heard(stem)
    notes = [n for n in faint if n in in_sure or n in in_mix or n in in_stem]
    notes = _with(notes, sure)
    notes = _with(notes, [n for n in stem if n in in_mix])
    heard = mix + stem
    if heard and np.mean([n["distorted"] for n in heard]) > DISTORTED:
        notes = _with(notes, mix)
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))
