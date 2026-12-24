import unittest

import numpy as np

from . import tuningfinder as tf
from .tuning import STANDARD

SHAPES = {(0, ""): [None, 3, 2, 0, 1, 0], (7, ""): [3, 2, 0, 0, 0, 3], (9, "m"): [None, 0, 2, 2, 1, 0], (2, ""): [None, None, 0, 2, 3, 2]}


def song(by):
    """Open chords, strummed for a while on a guitar moved by some semitones: (notes, segments)."""
    notes, segs = [], []
    for k in range(48):
        (root, quality), shape = list(SHAPES.items())[k % len(SHAPES)]
        notes += [{"start": 2.0 * k, "end": 2.0 * k + 1.8, "pitch": p + f + by, "conf": 0.9} for p, f in zip(STANDARD, shape) if f is not None]
        segs.append({"start": 2.0 * k, "end": 2.0 * k + 2, "root": (root + by) % 12, "quality": quality})
    return notes, segs


class TuningFinder(unittest.TestCase):
    def test_what_is_usual_adds_up_to_one(self):
        self.assertEqual(len(tf.USUAL), len(tf.GUITARS))
        heard, chords = np.zeros((2 * len(tf.SURE), tf.PITCHES), np.float32), np.zeros((12, 3), np.float32)
        self.assertAlmostEqual(float(tf.chances(heard, chords, tf.load()).sum()), 1, places=5)

    def test_open_chords_give_the_guitar_away(self):
        for by in (0, -1, 2):
            self.assertEqual(tf.find(*song(by)).open, tuple(p + by for p in STANDARD))

    def test_a_guitar_that_sounds_higher_has_a_capo(self):
        self.assertEqual(tf.find(*song(2)).capo, 2)
        self.assertEqual(tf.find(*song(-1)).capo, 0)

    def test_unsure_notes_are_counted_apart(self):
        rows = np.array([[0, 1, 40, 0.9], [0, 1, 45, 0.2]])
        x = tf.pitches(rows)
        self.assertEqual(x[0, [40 - tf.LOW, 45 - tf.LOW]].tolist(), [0.5, 0.5])
        self.assertEqual(x[-2, [40 - tf.LOW, 45 - tf.LOW]].tolist(), [1, 0])

    def test_a_few_notes_say_nothing(self):
        self.assertEqual(tf.find([], []).open, STANDARD)


if __name__ == "__main__":
    unittest.main()
