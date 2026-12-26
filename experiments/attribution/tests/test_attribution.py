import unittest

import numpy as np
import torch

from benchmark.tabs import Note
from experiments.attribution.consensus import swap
from experiments.attribution.identity import affinity, template
from experiments.attribution.physical import compete, support
from experiments.attribution.pretrain import encoder
from experiments.attribution.replay import details
from experiments.attribution.train import context
from leadsheet.guitar.tuning import STANDARD


class Enrollment(unittest.TestCase):
    def test_self_nearby_and_distant_copy_do_not_vote(self):
        z = torch.tensor([[1., 0.]])
        bank = torch.tensor([[.8, .6]] * 6 + [[1., 0.], [.96, .28]])
        times = torch.tensor([10.] * 7 + [1.])
        args = torch.zeros(1), torch.ones(1), z
        out = affinity(*args, (times, torch.ones(8), bank), "tone")
        self.assertAlmostEqual(float(out[0, 0]), .8, places=5)
        self.assertTrue(torch.equal(out[0, 3:], torch.zeros(3)))
        times[0] = 2.
        self.assertFalse(affinity(*args, (times, torch.ones(8), bank), "tone").any())

    def test_representation_dimensions(self):
        x = torch.zeros((5, 2, 3, 6, 12))
        self.assertEqual(encoder()(x).shape, (5, 32))
        self.assertTrue(torch.isfinite(template(x)).all())

    def test_stroke_context_stops_at_recording_edges(self):
        dt, ix = context(np.array([1., 2.]), np.array([53, 65]))
        self.assertTrue((ix[0, :6] == 0).all())
        self.assertTrue((ix[1, 5:] == 1).all())
        self.assertEqual(dt[0, -1, 1], 1.)


class Selection(unittest.TestCase):
    def test_main_precision_includes_unmatched_and_duplicate(self):
        ref = [Note(0., .5, 0, 5, 45)]
        est = [dict(start=0., pitch=p, string=0, fret=5) for p in (45, 45, 50)]
        self.assertEqual(details(ref, est, lambda t: t), dict(main_p=1/3, main_r=1., main_f=.5))

    def test_keep_each_pitch_count(self):
        raw = [dict(pitch=p, conf=c) for p in (44, 58) for c in (.25, .26, .27, .3, .4)]
        logits = np.zeros((10, 3))
        logits[1, 2] = 5
        after = swap(raw, logits)
        self.assertGreater(after[1], .28)
        for group in after.reshape(2, 5):
            self.assertEqual(sum(group > .28), 2)

    def test_occupied_low_string_and_ringing_open(self):
        bass = [dict(start=1., end=1.3, string=0, pitch=41, fret=1, conf=.9)]
        self.assertLess(compete(1., 40, STANDARD, bass, None, .3), 0.)
        self.assertGreater(compete(1., 64, STANDARD, bass, None, .3), 0.)
        high = [dict(start=.9, end=1.4, string=2, pitch=64, fret=14, conf=.9)]
        self.assertGreater(support(1., 40, STANDARD, high, None), 0.)
