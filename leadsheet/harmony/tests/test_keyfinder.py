import unittest

import numpy as np

from leadsheet.harmony import chords, keyfinder


def song(names, times=8):
    """Two bars a chord, over and over: [(root, quality), ...]."""
    return [{"root": r, "quality": q, "bass": r, "beats": 8, "bar": 1 + 2 * i, "beat_in_bar": 1}
            for i, (r, q) in enumerate(names * times)]


class Key(unittest.TestCase):
    unsure = np.full(24, 1 / 24)

    def find(self, names):
        return keyfinder.find(song(names), self.unsure, np.zeros(88))

    def test_every_key(self):
        for up in range(12):
            major = [((r + up) % 12, q) for r, q in ((0, ""), (9, "m"), (5, ""), (7, "7"), (0, ""))]
            minor = [((r + up) % 12, q) for r, q in ((0, "m"), (5, "m"), (7, "7"), (0, "m"))]
            self.assertEqual(self.find(major), (up, "major"))
            self.assertEqual(self.find(minor), (up, "minor"))

    def test_nothing_heard(self):
        self.assertIn(keyfinder.find([], self.unsure, np.zeros(88))[1], ("major", "minor"))


class Repeats(unittest.TestCase):
    def test_a_verse_learns_from_the_others(self):
        looks = np.eye(12)[np.tile([0, 0, 5, 5, 7, 7, 9, 9, 2, 2, 4, 4], 4)]
        w = chords.repeats(looks)
        self.assertTrue(all(abs(i - j) % 12 == 0 for i, j in zip(*np.nonzero(w > w.max() / 2))))
        self.assertEqual(w.trace(), 0)


if __name__ == "__main__":
    unittest.main()
