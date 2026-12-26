import unittest
from types import SimpleNamespace

import numpy as np

from benchmark.tabs import Note
from experiments.attacks.field import field
from experiments.attacks.probes import recurrent
from experiments.attacks.replay import exact, window


class ExactTab(unittest.TestCase):
    def test_counts_missing_extra_and_misplaced(self):
        ref = [Note(0., .5, 0, 5, 45), Note(1., 1.3, 1, 5, 50), Note(2., 3., 1, 6, 51)]
        est = [dict(start=t, pitch=p, string=s, fret=f) for t, p, s, f in (
            (.89, 45, 0, 5), (.9, 45, 0, 5), (1.05, 45, 1, 0),
            (2., 50, 2, 0), (4., 70, 5, 6), (4.01, 70, 5, 6))]
        fit = lambda t: t + 1.
        # The nearer duplicate wins the match even though its fingering is wrong.
        notes = window(SimpleNamespace(duration=3.), fit, est)
        self.assertEqual(len(notes), 4)
        self.assertEqual(exact(ref, notes, fit)["tab_r"], 0.)
        notes[1].update(string=0, fret=5)
        self.assertEqual(exact(ref, notes, fit), {"tab_r": 1 / 3, "tab_p": .25, "tab_f": 2 / 7})

    def test_empty_output_still_counts(self):
        self.assertEqual(exact([Note(0., 1., 0, 0, 40)], [], lambda t: t),
                         {"tab_p": 0., "tab_r": 0., "tab_f": 0.})


class Phrase(unittest.TestCase):
    def test_same_surroundings_at_different_bar_phases(self):
        notes = [dict(start=t + dt, pitch=p, conf=q if not dt else .8)
                 for t, q in ((2, .3), (9, .9)) for dt, p in ((-1, 40), (0, 47), (1, 50))]
        quiet = np.zeros((1200, 88))
        alone = ({"onset": quiet}, {"onset": quiet[::2], "onset2": quiet[::2]})
        output = recurrent(notes, np.arange(12), alone)
        self.assertGreater(output[1]["conf"], .3)
        self.assertLess(output[4]["conf"], .9)
        self.assertEqual(recurrent(notes[:3], np.arange(12), alone), notes[:3])


class PitchField(unittest.TestCase):
    def test_attacks_on_either_side_of_a_bin_and_incomplete_tail(self):
        guitar = {name: np.zeros((9, 88)) for name in ("onset", "frame")}
        band = {name: np.zeros((5, 88)) for name in ("onset", "frame", "onset2")}
        guitar["onset"][[3, 8], 31] = 1
        band["onset2"][2, 31] = 1
        x = field(guitar, band, (guitar, band))
        self.assertEqual(x.shape, (2, 88, 10))
        np.testing.assert_array_equal(x[:, 31, 0], [1, 0])
        np.testing.assert_array_equal(x[:, 31, 9], [0, 1])
