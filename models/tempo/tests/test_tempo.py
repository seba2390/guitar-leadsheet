import unittest

import numpy as np

from leadsheet.rhythm import meter
from .. import train


class Tempo(unittest.TestCase):
    def test_learns_which_grid_is_counted(self):
        rng, some = np.random.default_rng(0), []
        for k in range(60):
            best = int(rng.integers(3))
            some.append(("one", k % 5 == 0, [(rng.normal(0, 1, 4) + 4 * (j == best) * np.eye(4)[2], j == best) for j in range(3)]))
        self.assertGreater(train.right(some, train.learn(some)), 0.95)
        self.assertLess(train.right(some), 0.6)

    def test_sees_every_grid_and_leaves_the_engine_as_it_was(self):
        before = meter.tempo_model, meter.grid_score
        said = []

        def analyze():
            said.extend(meter.grid_score(meter.tempo_model(), [np.log2(bpm / 120), 0]) for bpm in (80, 40, 160))
        self.assertEqual([ok for _, ok in train.grids(analyze, 163)], [False, False, True])
        self.assertEqual(said, sorted(said, reverse=True))
        self.assertEqual(before, (meter.tempo_model, meter.grid_score))


if __name__ == "__main__":
    unittest.main()
