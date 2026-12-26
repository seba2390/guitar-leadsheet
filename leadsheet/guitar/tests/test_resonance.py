import unittest

import numpy as np

from leadsheet.guitar import resonance as ear
from leadsheet.guitar.tuning import Guitar, STANDARD


class Resonance(unittest.TestCase):
    def test_vote_once_per_pitch_per_second_on_both_clocks(self):
        for rate in (50, 100):
            frame = np.zeros((2*rate + 1, 88))
            frame[:rate, 3] = .5
            frame[rate, 3] = 1
            frame[-1, 3] = 2
            votes = ear.pool({"frame": frame}, rate)
            self.assertEqual(votes.shape, (2, 128))
            np.testing.assert_array_equal(votes[:, 24], [.5, 1])

    def test_same_sounding_guitar_is_only_considered_once(self):
        self.assertEqual(len(set(map(tuple, ear.WAYS))), len(ear.GUITARS))
        for g, row in zip(ear.GUITARS, ear.WAYS):
            self.assertEqual(g.open, tuple(row))
            self.assertGreaterEqual(g.capo, 0)
            self.assertEqual(tuple(p+g.capo for p in g.tuned), g.open)

    def test_canonical_open_names(self):
        for name in ("Open E", "Open A"):
            g, = [g for g in ear.GUITARS if g.name == name and not g.capo]
            self.assertEqual(ear.named(Guitar(g.open, 2)), g)

    def test_silence_and_short_recordings(self):
        for n in (0, 1, 15):
            values = ear.scores(np.zeros((4, n, 128), np.float32), np.zeros(48))
            self.assertTrue(np.isfinite(values).all())
            self.assertEqual(ear.GUITARS[values.argmax()], Guitar())

    def test_coherent_open_pitches_can_overcome_the_prior(self):
        x = np.zeros((4, 90, 128), np.float32)
        pitches = tuple(p+3 for p in STANDARD)
        x[:, :, pitches] = 1
        self.assertEqual(ear.GUITARS[ear.scores(x, np.zeros(48)).argmax()], Guitar(pitches, 3))

    def test_uncertain_wide_shifts_favour_the_middle_but_clear_evidence_wins(self):
        low, middle, high = [ear.GUITARS.index(Guitar(tuple(p + k for p in STANDARD), max(k, 0)))
                             for k in (-4, 0, 4)]
        votes = np.full(len(ear.GUITARS), -100.)
        votes[[low, middle, high]] = [0., -.2, -.1]
        self.assertEqual(ear.steady(votes).argmax(), middle)
        votes[high] = 10.
        self.assertEqual(ear.steady(votes).argmax(), high)

    def test_a_low_pitch_on_the_wide_stem_alone_is_not_a_floor(self):
        x = np.zeros((4, 120, 128), np.float32)
        x[3, :, 38] = 1
        weight = np.zeros(48)
        weak = ear.scores(x, weight)
        x[:2, :, 38] = 1
        strong = ear.scores(x, weight)
        standard = ear.GUITARS.index(Guitar())
        drop = ear.GUITARS.index(Guitar((38, *STANDARD[1:])))
        self.assertLess(weak[drop], weak[standard])
        self.assertGreater(strong[drop], strong[standard])
