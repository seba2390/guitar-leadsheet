import unittest

import numpy as np

from . import tuningfinder as tf
from .tuning import STANDARD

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
