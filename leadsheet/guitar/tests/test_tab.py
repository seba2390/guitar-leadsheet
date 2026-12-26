import unittest

import numpy as np

from leadsheet.guitar import tab, tuning


def struck(*pitches):
    return [{"start": 1.0, "end": 2.0, "pitch": p, "amp": 1.0} for p in pitches]


def costs(notes, wanted):
    """Each note is heard on the string it is `wanted` on; the others cost a little."""
    return np.array([[0.0 if s == w else 2.0 for s in range(6)] for _, w in zip(notes, wanted)])


class Place(unittest.TestCase):
    def test_open_string_cue_only_applies_in_the_chord(self):
        notes = [dict(n, start=t, conf=.9) for t in (0, 10, 20) for n in struck(64)]
        chord = dict(start=10, end=12, shape=[None, 3, 2, 0, 1, 0])
        heard = costs(notes, [4] * 3)
        adjusted = tab.follow(notes, heard, tuning.STANDARD, [chord], np.ones(3))
        self.assertEqual([n["fret"] for n in tab.place(notes, adjusted)], [5, 0, 5])

    def test_high_accompaniment_and_solo_line(self):
        notes = [dict(n, start=t, conf=.9) for t in range(40) for n in struck(55, 62, 66)]
        heard = costs(notes, [2, 3, 4] * 40)
        heard[:, 0] += 1  # the low E is less likely than the A string

        def first(played, attacks):
            adjusted = tab.follow(played, heard, tuning.STANDARD, [], attacks)
            return [n["fret"] for n in tab.place(played, adjusted)[:3]]

        self.assertEqual(first(notes, np.ones(len(notes))), [10, 12, 11])
        self.assertEqual(first(notes, np.zeros(len(notes))), [5, 7, 7])
        solo = [dict(n, start=i * .25) for i, n in enumerate(notes)]
        self.assertEqual(first(solo, np.ones(len(notes))), [5, 7, 7])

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

    def test_a_chord_that_comes_back_stays_in_one_place(self):
        a_minor = [(45, 1), (52, 2), (57, 3)]
        notes = [{**n, "start": 10.0 * k, "end": 10.0 * k + 1} for k in range(3) for n in struck(*(p for p, _ in a_minor))]
        cost = costs(notes, [s for _, s in a_minor] * 3)
        cost[6:] = costs(notes[6:], [0, 1, 2]) / 4  # the third time it is heard, faintly, a string lower
        placed = tab.place(notes, cost)
        self.assertEqual([n["string"] for n in placed], [1, 2, 3] * 3)

    def test_chords_in_a_row_slide_along_the_neck(self):
        pairs = [(57, 60), (59, 62), (60, 64), (62, 65)]
        notes = [{**n, "start": 0.5 * k, "end": 0.5 * k + 0.4} for k, pair in enumerate(pairs) for n in struck(*pair)]
        cost = costs(notes, [2, 3] * 4)
        cost[4:6] = costs(notes[4:6], [3, 4]) / 5  # one of them a little rather elsewhere
        self.assertEqual([n["string"] for n in tab.place(notes, cost)], [2, 3] * 4)
        cost[4:6] *= 20  # or much rather
        self.assertEqual([n["string"] for n in tab.place(notes, cost)], [2, 3] * 2 + [3, 4] + [2, 3])

    def test_off_the_neck(self):
        self.assertEqual(tab.place(struck(30, 100), np.zeros((2, 6))), [])
        self.assertEqual(tab.place([], np.zeros((0, 6))), [])


if __name__ == "__main__":
    unittest.main()
