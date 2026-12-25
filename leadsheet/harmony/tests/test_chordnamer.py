import unittest

import numpy as np

from leadsheet.harmony import chordnamer, chords
from leadsheet.harmony.chordnamer import NAMES, NONE


def at(root, name):
    return root * len(NAMES) + NAMES.index(name)


def table(*places):
    """A judge's table that is all but sure of these places, one a beat."""
    out = np.full((len(places), NONE + 1), -8.0)
    out[np.arange(len(places)), places] = 0
    return out


class ChordNamer(unittest.TestCase):
    def test_which_name_a_quality_counts_as(self):
        kind = {q: NAMES[k] for q, k in zip(chords.QNAMES, chordnamer.KIND)}
        self.assertEqual([kind[q] for q in ("", "add9", "9", "13", "maj9", "m", "m9")], ["", "", "7", "7", "maj7", "m", "m7"])
        self.assertEqual({kind[q] for q in ("6", "m6", "sus4", "5", "dim", "aug", "m7(b5)", "m(maj7)")}, {"other"})

    def test_clues_are_counted_from_the_root(self):
        c_major = np.zeros((1, 12))
        c_major[0, [0, 4, 7]] = 1
        seen = chordnamer._by_root(c_major)[0]
        self.assertEqual(np.flatnonzero(seen[0]).tolist(), [0, 4, 7])
        self.assertEqual(np.flatnonzero(seen[9]).tolist(), [3, 7, 10])  # from A: the top of an Am7

    def test_a_note_fills_its_share_of_each_beat(self):
        beats = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
        played = chordnamer._played([{"start": 0.5, "end": 2.0, "pitch": 60}], beats)
        self.assertEqual(played[:, 60].tolist(), [0.5, 1.0, 0.0])

    def test_one_odd_beat_is_not_a_new_chord(self):
        c, g = at(0, ""), at(7, "")
        unsure = table(c, c, c, c, g, g, g, g)
        unsure[1, c], unsure[1, g] = -1.0, 0.0
        self.assertEqual(chordnamer.follow(unsure, [1, 2, 3, 4] * 2, 4).tolist(), [c] * 4 + [g] * 4)

    def test_a_seventh_is_decided_for_the_whole_song(self):
        path = np.array([at(9, "m"), at(9, "m7"), at(0, ""), at(0, "maj7"), NONE, at(2, "other")])
        heard = {"beats": np.ones(6), "seventh": np.array([[0.1, 0, 0.9, 0], [0.7, 0, 0.3, 0], [0.4, 0.5, 0.1, 0],
                                                           [0.9, 0.1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])}
        self.assertEqual(chordnamer.with_sevenths(path, heard).tolist(),
                         [at(9, "m7")] * 2 + [at(0, "")] * 2 + [NONE, at(2, "other")])

    def test_the_same_song_in_another_key_gets_the_same_names(self):
        if not chordnamer.WEIGHTS.exists():
            self.skipTest("not trained yet")
        model = chordnamer.load()
        x = np.random.default_rng(0).random((20, 12, model["in_w"].shape[2]), np.float32)
        here, up = chordnamer.judge(x, model), chordnamer.judge(np.roll(x, 3, 1), model)
        self.assertTrue(np.allclose(np.exp(here).sum(1), 1, atol=1e-3))
        self.assertTrue(np.allclose(np.roll(here[:, :-1].reshape(20, 12, -1), 3, 1), up[:, :-1].reshape(20, 12, -1), atol=1e-3))


if __name__ == "__main__":
    unittest.main()
