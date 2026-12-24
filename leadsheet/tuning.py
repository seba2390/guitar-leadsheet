"""How the guitar is tuned and where its capo is, and what that changes.

Everything that chooses strings, frets and shapes knows a guitar in standard tuning. So the notes are
first moved to where such a guitar would have them under the same fingers (`Guitar.fretted`), and what
comes out is moved back. A capo, or all strings tuned down alike, needs no more than that. In a drop or
open tuning some strings are also apart from the others by more or less than usual (`Guitar.strings`).
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

STANDARD = (40, 45, 50, 55, 59, 64)  # E2 A2 D3 G3 B3 E4, low E first
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
SHARPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
FLATS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
CALLED = {(0,) * 6: "Standard", (-1,) * 6: "Half step down", (-2,) * 6: "Whole step down",
          (-2, 0, 0, 0, -2, -2): "DADGAD", (-2, 0, 0, -1, -2, -2): "Open D", (-2, -2, 0, 0, 0, -2): "Open G",
          (0, 2, 2, 1, 0, 0): "Open E", (0, 0, 2, 2, 2, 0): "Open A", (-2, 0, 0, 0, 0, -2): "Double drop D"}


@dataclass(frozen=True)
class Guitar:
    open: tuple = STANDARD  # what the open strings sound, capo included, lowest first
    capo: int = 0

    @property
    def by(self):
        """How far most strings are from standard tuning, in semitones."""
        steps = Counter(int(a - b) for a, b in zip(self.open, STANDARD))
        return max(steps, key=lambda d: (steps[d], -abs(d)))

    @property
    def strings(self):
        """The open strings once that is taken off: standard tuning, but for strings that differ from the rest."""
        return tuple(p - self.by for p in self.open)

    @property
    def tuned(self):
        """What the open strings are tuned to, without the capo."""
        return tuple(p - self.capo for p in self.open)

    @property
    def letters(self):
        low, *rest = (a - b for a, b in zip(self.tuned, STANDARD))
        alike = len(set(rest)) == 1 and low in (rest[0], rest[0] - 2)
        names = NAMES if not alike else SHARPS if low in (-3, -5) else FLATS  # Eb Ab Db ..., but C# G# C# ...
        return " ".join(names[p % 12] for p in self.tuned)

    @property
    def name(self):
        steps = tuple(a - b for a, b in zip(self.tuned, STANDARD))
        if len(set(steps[1:])) == 1 and steps[0] == steps[1] - 2 and steps[1] <= 0:
            return "Drop " + NAMES[self.tuned[0] % 12]
        return CALLED.get(steps, self.letters)

    def fretted(self, notes):
        """The notes as a guitar in standard tuning would sound them under the same fingers."""
        return [{**n, "pitch": n["pitch"] - self.by} for n in notes] if self.by else notes

    def sounding(self, notes):
        return [{**n, "pitch": n["pitch"] + self.by} for n in notes] if self.by else notes

    def heard(self, table):
        """Guitarnet's frames x 88 notes, moved like `fretted`."""
        return _along(table, self.by) if self.by else table

    def frets(self, table):
        """FretNet's frames x 6 x (silent, fret 0, 1, ...), which takes every guitar for one in standard
        tuning, with the frets of this one."""
        out = table.copy()
        for k, (ours, usual) in enumerate(zip(self.open, STANDARD)):
            out[:, k, 1:] = _along(table[:, k, 1:], ours - usual)
        return out


def _along(table, by):
    """Column i + by in the place of column i; nothing where there is none."""
    out, n = np.zeros_like(table), table.shape[1]
    out[:, max(-by, 0):min(n - by, n)] = table[:, max(by, 0):min(n + by, n)]
    return out


def read(text):
    """The open strings of "D A D G B E" (lowest first), each as near its usual pitch as can be, or of "standard"."""
    if text.strip().lower() == "standard":
        return STANDARD
    names = text.replace("♭", "b").replace("♯", "#").split()
    if len(names) != 6 or any(n[0].upper() not in NOTES or set(n[1:]) - {"b", "#"} for n in names):
        raise ValueError(f"a tuning is six notes, lowest first, like D A D G B E; not {text!r}")
    steps = [((NOTES[n[0].upper()] + n.count("#") - n[1:].count("b") - usual + 6) % 12) - 6 for n, usual in zip(names, STANDARD)]
    return tuple(p + d for p, d in zip(STANDARD, steps))


def asked(options):
    """(the open strings without the capo, the capo's fret) that the options "tuning" and "capo" name, or "guitar" (for
    the benchmark); None for what is to be found out."""
    if "guitar" in options:
        strings, capo = options["guitar"]
        return tuple(p - capo for p in strings), capo
    text, capo = str(options.get("tuning", "auto")), str(options.get("capo", "auto"))
    return None if text == "auto" else read(text), None if capo == "auto" else int(capo)
