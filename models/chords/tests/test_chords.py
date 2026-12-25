import unittest

from leadsheet.harmony import chordnamer
from .. import train


class Chords(unittest.TestCase):
    def test_every_plain_name_has_a_place_of_its_own(self):
        names = ["C:maj", "C:7", "C:maj7", "C:min", "C:min7", "G:maj", "G:min7", "B:7"]
        places = [train.place(n) for n in names]
        self.assertEqual(len(set(places)), len(names))
        self.assertEqual(places[5] - places[0], 7 * train.SIZE)  # G lies seven roots above C
        self.assertEqual(train.place("C:sus4") % train.SIZE, chordnamer.OTHER)
        self.assertEqual((train.place("N"), train.place("X")), (chordnamer.NONE, -1))

    def test_a_beat_has_the_chord_that_fills_it(self):
        known = [(0.0, 1.7, "C:maj"), (1.7, 3.0, "G:7")]
        want = train.on_beats(known, [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertEqual(want.tolist(), [train.place("C:maj")] * 2 + [train.place("G:7"), -1])  # nothing is known of the last

if __name__ == "__main__":
    unittest.main()
