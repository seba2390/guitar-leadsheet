import unittest

import numpy as np

try:
    from madmom.features.downbeats import DBNDownBeatTrackingProcessor

    from leadsheet.rhythm import bartrack
except ImportError:
    bartrack = None


def heard(bar, bpm, seconds, noise, seed):
    """Beat and downbeat activations of a steady, somewhat unclear performance."""
    rng, n = np.random.default_rng(seed), int(seconds * 100)
    act = rng.uniform(0.001, noise, (n, 2))
    times, k = np.cumsum(60 / bpm * rng.normal(1, 0.02, int(seconds * bpm / 60) - 1)), 0
    for t in times:
        i = int(t * 100)
        if i < n and rng.random() > 0.1:
            act[i, 1 if k % bar == 0 else 0] = rng.uniform(0.4, 0.95)
        k += 1
    return (act / np.maximum(act.sum(1, keepdims=True) / 0.98, 1)).astype(np.float32)


@unittest.skipIf(bartrack is None, "needs madmom and numba")
class SameAsMadmom(unittest.TestCase):
    def test_same_beats(self):
        cases = [(4, 120, 0.05, 55, 215), (3, 92, 0.2, 55, 215), (7, 160, 0.3, 55, 215), (5, 70, 0.1, 63, 77),
                 (4, 200, 0.45, 180, 220)]
        for seed, (bar, bpm, noise, low, high) in enumerate(cases):
            act = heard(bar, bpm, 25, noise, seed)
            slow = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4, 5, 7], fps=100, min_bpm=low, max_bpm=high)
            np.testing.assert_array_equal(bartrack.beats(act, [3, 4, 5, 7], low, high), slow(act))
            for hmm in slow.hmms:
                path, p = hmm.viterbi(act)
                mine, q = bartrack.best_path(hmm.transition_model.state_space, hmm.observation_model, act)
                self.assertAlmostEqual(p, q, places=6)
                np.testing.assert_array_equal(mine, path)

    def test_silence(self):
        self.assertEqual(len(bartrack.beats(np.zeros((500, 2), np.float32), [3, 4], 55, 215)), 0)


if __name__ == "__main__":
    unittest.main()
