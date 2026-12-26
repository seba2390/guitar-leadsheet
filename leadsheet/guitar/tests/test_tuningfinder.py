import unittest

import numpy as np

from leadsheet.guitar import tuningfinder as tf
from leadsheet.guitar.tuning import STANDARD

SHAPES = {(0, ""): [None, 3, 2, 0, 1, 0], (7, ""): [3, 2, 0, 0, 0, 3], (9, "m"): [None, 0, 2, 2, 1, 0], (2, ""): [None, None, 0, 2, 3, 2]}


def song(by):
    """Open chords, strummed for a while on a guitar moved by some semitones."""
    return [{"start": 2.0 * k + 0.5 * n, "end": 2.0 * k + 0.5 * n + 0.45, "pitch": p + f + by, "conf": 0.9}
            for k in range(60) for n in range(4) for p, f in zip(STANDARD, list(SHAPES.values())[k % len(SHAPES)]) if f is not None]


def tone(pitch, long=4.0, loud=1.0):
    """A string's sound with its first partials, at the rate the lowest notes are looked up in."""
    t = np.arange(int(long * tf.RATE)) / tf.RATE
    return np.float32(loud * sum(np.sin(2 * np.pi * k * 440 * 2 ** ((pitch - 69) / 12) * t) / k for k in (1, 2, 3)))


class TuningFinder(unittest.TestCase):
    def test_what_is_usual_adds_up_to_one(self):
        self.assertEqual(len(tf.USUAL), len(tf.GUITARS))
        self.assertAlmostEqual(float(tf.USUAL.sum()), 1, places=5)
        self.assertAlmostEqual(float(tf.chances(tf.table(song(0)), None, tf.load()).sum()), 1, places=5)

    def test_open_chords_give_the_guitar_away(self):
        for by in (0, -1, 2):
            self.assertEqual(tf.find(song(by)).open, tuple(p + by for p in STANDARD))

    def test_a_guitar_that_sounds_higher_has_a_capo(self):
        self.assertEqual(tf.find(song(2)).capo, 2)
        self.assertEqual(tf.find(song(-1)).capo, 0)

    def test_open_tunings_are_known(self):
        names = {kind: guitar.name for kind, by, guitar in tf.GUITARS if by == 0}
        self.assertEqual(names, {"standard": "Standard", "drop": "Drop D", "DADGAD": "DADGAD", "open D": "Open D",
                                 "open G": "Open G", "double drop": "Double drop D"})

    def test_a_few_notes_say_nothing(self):
        self.assertEqual(tf.find([]).open, STANDARD)

    def test_what_the_player_said_holds(self):
        """The finder works out the rest: of the tuning and the capo, whichever is left open."""
        drop, down = (38, *STANDARD[1:]), tuple(p - 1 for p in STANDARD)
        self.assertEqual(tf.find([], None, None, drop, 2), tf.Guitar(tuple(p + 2 for p in drop), 2))
        self.assertEqual(tf.find([], None, None, None, 3), tf.Guitar(tuple(p + 3 for p in STANDARD), 3))
        for tuned in (STANDARD, drop, down):
            some = tf.possible(tuned)
            self.assertIn(tf.Guitar(tuple(p + 4 for p in tuned), 4), [g for *_, g in some])
            self.assertEqual({g.tuned for *_, g in some}, {tuned})
        some = tf.possible(capo=0)
        self.assertEqual({g.capo for *_, g in some}, {0})
        self.assertTrue({drop, down, STANDARD} <= {g.open for *_, g in some})
        self.assertLessEqual(max(g.open[1] for *_, g in some), STANDARD[1])
        for k, _, guitar in tf.possible(capo=2):
            self.assertEqual((guitar.open, guitar.capo), (tf.GUITARS[k][2].open, 2))
        notes = [{"start": k / 4, "end": k / 4 + 0.2, "pitch": STANDARD[k % 6] + 2, "conf": 0.9} for k in range(80)]
        self.assertEqual(tf.find(notes, None, None, STANDARD).tuned, STANDARD)
        self.assertEqual(tf.find(notes, None, None, None, 2).capo, 2)
        odd = (40, 45, 50, 55, 57, 64)
        self.assertEqual(tf.find(notes, None, None, odd), tf.Guitar(odd))  # a tuning it doesn't know: no capo then

    def test_the_picture_has_what_starts_and_what_sounds(self):
        x = tf.picture(np.array([[10, 10.4, 40, 0.9], [10, 10.2, 45, 0.1]]))
        self.assertEqual(x.shape, (4, tf.PITCHES, 512))
        self.assertEqual(x[1:, 40 - tf.BOTTOM, :4].tolist(), [[1, 0, 0, 0], [np.float32(0.9)] * 3 + [0], [1, 1, 1, 0]])
        self.assertEqual(x[1].sum(), 1)  # the other is too unsure

    def test_a_low_note_belongs_to_who_plays_it(self):
        rows, quiet = np.array([[1.0, 2.0, 38, 0.9]]), 0.05
        guitar = tf.loudness(rows, (tone(38), quiet * tone(38), 1.0))
        bass = tf.loudness(rows, (quiet * tone(38), tone(38), 1.0))
        self.assertGreater(tf.shares(guitar)[0], 0.9)
        self.assertLess(tf.shares(bass)[0], 0.1)
        self.assertEqual(tf.lowest(rows, bass)[0][38], 0)
        self.assertEqual(tf.lowest(rows, guitar)[0][38], 1000)

    def test_the_loudness_says_whose_a_deep_note_is(self):
        rows = np.array([[1.0, 2.0, 38, 0.5], [1.0, 2.0, 50, 0.5]])
        net, chance = tf.load(), {}
        for name, sound in (("guitar", (tone(38), 0.05 * tone(38), 1.0)), ("bass", (0.05 * tone(38), tone(38), 1.0))):
            after = tf.whose(rows, tf.loudness(rows, sound), net)
            chance[name] = after[0, 3]
            self.assertEqual(after[1, 3], 0.5)  # high enough to be left alone
        self.assertGreater(chance["guitar"], chance["bass"] + 0.1)
        self.assertEqual(rows[0, 3], 0.5)

    def test_a_bass_an_octave_below_is_not_the_guitar(self):
        """Its overtones are left where the guitar is, but it sounds far more of the first of them itself."""
        rows = np.array([[1.0, 2.0, 38, 0.9]])
        self.assertLess(tf.shares(tf.loudness(rows, (0.1 * tone(26), tone(26), 1.0)))[0], 0.3)

    def test_extreme_stem_ratios_saturate_before_squaring(self):
        net = {"whose.middle": np.zeros(11), "whose.spread": np.ones(11)}
        signs = np.zeros((2, 11))
        signs[:, :4] = [[-3, 3, -3, 3], [-9, 8, -7, 6]]
        signs[:, 4] = 4
        x = tf.told(signs, net)
        np.testing.assert_array_equal(x[0], x[1])
        np.testing.assert_array_equal(x[0, 12:17], [8, 8, 8, 8, 15])

    def test_low_notes_speak_for_the_guitar_that_has_them(self):
        count = np.zeros(tf.HIGH)
        count[38] = 50
        x, at = tf.strings_heard(count, 1000), {(k, by): i for i, (k, by, _) in enumerate(tf.GUITARS)}
        self.assertGreater(x[0, at["drop", 0]], x[0, at["standard", 0]])
        self.assertGreater(x[1, at["standard", 0]], x[1, at["drop", 0]])  # too low for it

    def test_without_the_bass_apart_every_note_counts(self):
        self.assertEqual(tf.lowest(np.array([[0, 1, 40, 0.9]]))[0][40], 1000)


if __name__ == "__main__":
    unittest.main()
