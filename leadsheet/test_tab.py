import unittest

import numpy as np

from leadsheet import tab, tuning


def struck(*pitches):
    return [{"start": 1.0, "end": 2.0, "pitch": p, "amp": 1.0} for p in pitches]


def costs(notes, wanted):
    """Each note is heard on the string it is `wanted` on; the others cost a little."""
    return np.array([[0.0 if s == w else 2.0 for s in range(6)] for _, w in zip(notes, wanted)])


class Place(unittest.TestCase):
    def test_a_chord_stays_where_it_is_heard(self):
        notes = struck(45, 52, 57, 60, 64)  # open A minor
        placed = tab.place(notes, costs(notes, [1, 2, 3, 4, 5]))
        self.assertEqual([(n["string"], n["fret"]) for n in placed], [(1, 0), (2, 2), (3, 2), (4, 1), (5, 0)])

    def test_one_hand_reaches_every_stroke(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            notes = struck(*rng.integers(40, 83, rng.integers(2, 9)))
            placed = tab.place(notes, rng.uniform(0, 12, (len(notes), 6)))
            fretted = [n["fret"] for n in placed if n["fret"]]
            self.assertLessEqual(max(fretted, default=0) - min(fretted, default=0), tab.REACH)
            self.assertEqual(len({n["string"] for n in placed}), len(placed))
            self.assertTrue(all(tuning.STANDARD[n["string"]] + n["fret"] == n["pitch"] for n in placed))

    def test_a_note_out_of_reach_is_left_out(self):
        notes = struck(41, 48, 53, 82)  # F at the first fret, and a note only the 18th has
        placed = tab.place(notes, costs(notes, [0, 1, 2, 5]))
        self.assertEqual([n["pitch"] for n in placed], [41, 48, 53])

    def test_off_the_neck(self):
        self.assertEqual(tab.place(struck(30, 100), np.zeros((2, 6))), [])
        self.assertEqual(tab.place([], np.zeros((0, 6))), [])


if __name__ == "__main__":
    unittest.main()
