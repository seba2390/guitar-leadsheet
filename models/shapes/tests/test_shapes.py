import unittest

import numpy as np

from leadsheet.guitar.tuning import STANDARD
from leadsheet.harmony import chords
from .. import train

C, G = (-1, 3, 2, 0, 1, 0), (3, 2, 0, 0, 0, 3)


def strummed(frets, start, seconds=1.0, times=1):
    """Rows of start, string, pitch and length."""
    return [(start + k * seconds, s, STANDARD[s] + f, seconds) for k in range(times) for s, f in enumerate(frets) if f >= 0]


class Shapes(unittest.TestCase):
    def test_a_chord_lasts_until_the_hand_moves(self):
        found = train.chords_of(np.array(strummed(C, 0, times=3) + strummed(G, 3, times=2), float), STANDARD)
        self.assertEqual([tuple(row[2:].astype(int)) for row in found], [C, G])
        self.assertEqual(found[:, 0].tolist(), [0, 3])

    def test_a_string_that_only_just_sounds_is_not_held(self):
        notes = np.array([(0, 1, 48, 2.0), (0, 2, 52, 2.0), (0, 5, 64, 0.1)], float)
        self.assertEqual(train.held(notes, 0, 2, STANDARD).tolist(), [-1, 3, 2, -1, -1, -1])

    def test_names_the_chord_that_sounds(self):
        segs = np.array([[0.0, 1.0], [1.0, 2.0]])
        root, kind = train.named(train.sounding(segs, np.array(strummed(C, 0) + strummed(G, 1), float)), np.eye(12)[[0, 7]])
        self.assertEqual((root.tolist(), [chords.QNAMES[k] for k in kind]), ([0, 7], [chords.QNAMES[0]] * 2))

    def test_notes_lie_on_strings_that_have_them(self):
        rng = np.random.default_rng(0)
        notes = np.array([(t, t + 1, STANDARD[s] + f, 1.0, s) for t in range(40) for s, f in enumerate(C) if f >= 0], float)
        placed = train.on_strings(rng, notes, STANDARD)
        self.assertTrue((placed[:, 3] >= 0).all())
        self.assertGreater(len(placed), 0.9 * len(notes))

if __name__ == "__main__":
    unittest.main()
