import unittest

import numpy as np
import torch

from experiments.string_sound import listen
from models.stringnet import model


class Listen(unittest.TestCase):
    def test_windows_stay_on_one_guitar_in_pitch_order(self):
        d = dict(song=np.repeat([1, 2], 8), track=np.tile([0, 1], 8),
                 pitch=np.tile([57, 48, 52, 50], 4), t=np.repeat([0, 1, 0, 1], 4))
        rows = listen.windows(d, length=3)
        self.assertEqual(len(rows), 8)
        for key in ("track", "song"):
            self.assertTrue((np.diff(d[key][rows]) == 0).all())
        self.assertEqual(rows[0].tolist(), [2, 0, 6])
        self.assertEqual(len(listen.windows(d)), 0)

    def test_even_short_tracks_and_last_notes_get_valid_strings(self):
        n = 55
        d = dict(song=np.r_[0, np.ones(n - 1)], pitch=np.full(n, 42), start=np.arange(n)[::-1])
        notes = dict(P=torch.zeros(n, 8, 24, 21), M=torch.zeros(n, 3, 48), O=torch.zeros(n, 24, 21),
                     near=torch.zeros(n, 61), midi=torch.full((n,), 42),
                     fret=torch.tensor([2, -3, -8, -13, -17, -22]).repeat(n, 1))
        x = listen.features(model.StringNet().eval(), notes)
        p = listen.predict(listen.Passage(x.shape[1]).eval(), x, d)
        self.assertTrue(np.isfinite(p).all())
        np.testing.assert_array_equal(p.argmax(1), np.zeros(n))
        self.assertTrue((p[:, 1:] == -12).all())
