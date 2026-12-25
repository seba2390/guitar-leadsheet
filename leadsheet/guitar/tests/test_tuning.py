import unittest

import numpy as np

from leadsheet.guitar import shapes, tab, tuning
from leadsheet.guitar.tuning import STANDARD, Guitar

DROP_D = (38, *STANDARD[1:])


class Tuning(unittest.TestCase):
    def test_reads_what_people_write(self):
        self.assertEqual(tuning.read("standard"), STANDARD)
        self.assertEqual(tuning.read("D A D G B E"), DROP_D)
        self.assertEqual(tuning.read("Eb Ab Db Gb Bb Eb"), tuple(p - 1 for p in STANDARD))
        self.assertEqual(tuning.read("D♯ G♯ C♯ F♯ A♯ D♯"), tuple(p - 1 for p in STANDARD))
        for wrong in ("E A D G B", "E A D G B H", ""):
            with self.assertRaises(ValueError):
                tuning.read(wrong)

    def test_a_guitar_is_a_standard_one_moved_but_for_the_strings_that_differ(self):
        for guitar, by, strings, name in (
                (Guitar(), 0, STANDARD, "Standard"), (Guitar(tuple(p + 3 for p in STANDARD), 3), 3, STANDARD, "Standard"),
                (Guitar(DROP_D), 0, DROP_D, "Drop D"), (Guitar(tuple(p - 1 for p in DROP_D)), -1, DROP_D, "Drop C#"),
                (Guitar(tuple(p - 1 for p in STANDARD)), -1, STANDARD, "Half step down"),
                (Guitar((38, 45, 50, 55, 57, 62)), 0, (38, 45, 50, 55, 57, 62), "DADGAD")):
            self.assertEqual((guitar.by, guitar.strings, guitar.name), (by, strings, name))
        self.assertEqual(Guitar(tuple(p + 3 for p in STANDARD), 3).letters, "E A D G B E")  # without the capo
        self.assertEqual(Guitar(tuple(p - 1 for p in STANDARD)).letters, "Eb Ab Db Gb Bb Eb")
        self.assertEqual(Guitar(tuple(p - 1 for p in DROP_D)).letters, "C# G# C# F# A# D#")

    def test_what_is_asked_for(self):
        self.assertEqual(tuning.asked({}), (None, None))
        self.assertEqual(tuning.asked({"capo": "2"}), (None, 2))
        self.assertEqual(tuning.asked({"tuning": "D A D G B E", "capo": "auto"}), (DROP_D, None))
        self.assertEqual(tuning.asked({"guitar": (tuple(p + 2 for p in DROP_D), 2)}), (DROP_D, 2))

    def test_frets_heard_as_in_standard_tuning_become_the_guitars_own(self):
        heard = np.zeros((1, 6, 22))
        heard[0, 1, 1 + 2] = 1  # B2, which a guitar with a capo on 2 plays open
        self.assertEqual(Guitar(tuple(p + 2 for p in STANDARD), 2).frets(heard)[0, 1].argmax(), 1)
        self.assertEqual(Guitar(tuple(p - 1 for p in STANDARD)).frets(heard)[0, 1].argmax(), 1 + 3)
        np.testing.assert_array_equal(Guitar().frets(heard), heard)

    def test_notes_go_to_the_frets_of_the_guitar(self):
        for guitar in (Guitar(), Guitar(DROP_D), Guitar(tuple(p - 1 for p in DROP_D)), Guitar(tuple(p + 5 for p in STANDARD), 5)):
            strum = [{"start": 1.0, "end": 2.0, "amp": 1.0, "pitch": p + f} for p, f in zip(guitar.open, (0, 0, 0, 2, 3, 2))]
            fretted = guitar.fretted(strum)
            costs = np.where(np.eye(6), 0.0, 1.0)
            placed = guitar.sounding(tab.place(fretted, costs, guitar.strings))
            self.assertEqual([(n["string"], n["fret"]) for n in placed], list(enumerate((0, 0, 0, 2, 3, 2))))
            self.assertEqual([n["pitch"] for n in placed], [n["pitch"] for n in strum])

    def test_shapes_spell_what_the_strings_sound(self):
        power = next(i for i, f in enumerate(shapes.fingerings()) if list(f) == [0, 0, 0, -1, -1, -1])
        self.assertEqual(shapes.quality_of(power, 2, DROP_D), "5")  # three open strings: D5
        self.assertNotEqual(shapes.quality_of(power, 2), "5")
        self.assertEqual(shapes.pitches_of(power, DROP_D), [38, 45, 50])


if __name__ == "__main__":
    unittest.main()
