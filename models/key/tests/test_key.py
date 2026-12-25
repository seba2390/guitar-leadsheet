import unittest

import numpy as np

from .. import train


class Key(unittest.TestCase):
    def test_learns_which_clue_tells_the_key(self):
        rng, songs = np.random.default_rng(0), []
        for _ in range(80):
            key, clues = int(rng.integers(24)), rng.normal(0, 1, (24, 3))
            clues[key, 1] += 5  # only the second one knows
            songs.append((0, clues, key))
        weights = train.learn(songs)
        self.assertGreater(weights[1], 5 * np.abs(weights[[0, 2]]).max())
        self.assertGreater(np.mean([(x @ weights).argmax() == key for _, x, key in songs]), 0.95)

if __name__ == "__main__":
    unittest.main()
