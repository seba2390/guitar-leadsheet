import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from leadsheet.notes import notechooser
from .. import train


def song(seed, n=600):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (n, 4))
    played = x[:, 2] > 0.3
    return SimpleNamespace(x=x, inside=np.arange(n) < n - 50, anyone=played, own=played & (x[:, 0] > 0), total=int(played.sum()))


class Notes(unittest.TestCase):
    def test_second_look_never_trains_on_predictions_influenced_by_the_held_artist(self):
        songs = [SimpleNamespace(fold=k, x=np.array([[k]])) for k in range(train.FOLDS)]
        pool = SimpleNamespace(map=lambda fn, jobs, chunksize: list(map(fn, jobs)))

        def learn(rows, group):
            seen = {s.fold for s in group}
            for x, s in zip(rows, group):
                borrowed = set(x[0, 1:])
                self.assertNotIn(s.fold, borrowed)
                self.assertLessEqual(borrowed, seen)
            return {"seen": sorted(seen)}

        with patch.object(train, "learn", learn), \
                patch.object(notechooser, "chances", lambda x, model: model["seen"]), \
                patch.object(train, "second_rows", lambda s, p: np.array([[s.fold, *p]])):
            train.teach(songs, pool)

    def test_learns_which_notes_are_played(self):
        songs, other = [song(1), song(2)], song(3)
        chance = notechooser.chances(other.x, train.learn([s.x for s in songs], songs))
        self.assertGreater(((chance > 0.5) == other.anyone).mean(), 0.95)

    def test_the_score_counts_wrong_and_missing_notes(self):
        yes, no = np.ones(4, bool), np.zeros(4, bool)
        s = SimpleNamespace(inside=yes, anyone=np.array([1, 1, 0, 0], bool), own=np.array([1, 1, 0, 0], bool), total=4)
        self.assertAlmostEqual(train.f_score(s, np.array([0.9, 0.9, 0.1, 0.1]), 0.5), 2 / 3)  # all right, half of them found
        self.assertAlmostEqual(train.f_score(s, np.array([0.9, 0.9, 0.9, 0.9]), 0.5), 0.5)
        self.assertEqual(train.f_score(s, no * 0.0, 0.5), 0.0)

if __name__ == "__main__":
    unittest.main()
