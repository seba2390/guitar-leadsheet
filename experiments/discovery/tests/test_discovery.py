import unittest

import numpy as np
import torch

from experiments.discovery.direct import peaks_of
from experiments.discovery.extract import remote
from experiments.discovery.fusion import additional, witness
from experiments.discovery.practice import FPS, KEYS, PITCH


class DirectReader(unittest.TestCase):
    def test_sustained_note_and_nearby_lower_peak_on_recording_clock(self):
        maps = torch.zeros(2, FPS, KEYS)
        maps[0, 10, 1] = .9
        maps[0, 12, 1] = .7
        maps[1, 10:26, 1] = .8
        note, = peaks_of(maps, 1.02)
        self.assertEqual(note["pitch"], PITCH + 1)
        self.assertAlmostEqual(note["start"], 10 / FPS / 1.02)
        self.assertAlmostEqual(note["end"], 26 / FPS / 1.02)

    def test_witness_outside_guitar_range_is_silent_not_edge_pitch(self):
        maps = np.zeros((2, FPS, KEYS))
        maps[0, 10, [0, -1]] = [.9, .7]
        notes = [dict(start=.2, pitch=p) for p in (PITCH-1, PITCH, PITCH+KEYS-1, PITCH+KEYS)]
        evidence = witness(notes, [maps])
        np.testing.assert_allclose(evidence[:, 0], [0., .9, .7, 0.])

    def test_novel_attacks_exclude_same_pitch_on_recording_clock(self):
        raw = [dict(start=1., pitch=50)]
        peaks = [dict(start=t, pitch=p) for t, p in [(1.102, 50), (1.103, 50), (1., 51)]]
        self.assertEqual(additional(raw, peaks, 1.02), peaks[1:])


class Conditioning(unittest.TestCase):
    def test_no_local_clip_and_abstain_without_six_remote_clips(self):
        t = np.arange(0., 28., 4.)
        valid, ix = remote(t, np.array([8., 32.]))
        self.assertEqual(valid.tolist(), [False, True])
        self.assertTrue(np.all(abs(t[ix[1]] - 32.) >= 8))
