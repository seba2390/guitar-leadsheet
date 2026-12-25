import unittest

import numpy as np
import torch

from .. import train


class Voicing(unittest.TestCase):
    def test_learns_which_pitches_are_held(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, (4000, 6)).astype(np.float32)
        held = x[:, 1] > 0.2
        net = train.train([(0, x[:3000], held[:3000], np.ones(3000))], epochs=20)
        with torch.no_grad():
            said = net(torch.from_numpy(x[3000:]))[:, 0].numpy() > 0
        self.assertGreater((said == held[3000:]).mean(), 0.93)

if __name__ == "__main__":
    unittest.main()
