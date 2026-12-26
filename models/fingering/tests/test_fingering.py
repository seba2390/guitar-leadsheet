import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from benchmark import run, tabs
from leadsheet.guitar import fingering
from leadsheet.guitar.tuning import STANDARD
from .. import train


def song(rng, n=400):
    """A tab with one guitar and a bass."""
    string, fret = rng.integers(0, 6, n), rng.integers(0, 12, n)
    start = np.arange(n) * 0.2
    own = np.c_[start, string, np.array(STANDARD)[string] + fret, np.full(n, 0.2)]
    return 0, [(own, 0, STANDARD)], [np.c_[start, np.full(n, -1), rng.integers(30, 45, n), np.full(n, 0.2)]]


class Fingering(unittest.TestCase):
    def test_unchecked_audio_cannot_lend_sounds_to_passage_practice(self):
        notes = [tabs.Note(t, t + 0.1, 0, 0, 40) for t in np.arange(1, 5, 0.2)]
        main = tabs.Track("Guitar", STANDARD, 0, notes, 25)
        tab = SimpleNamespace(tracks=[main], spans=[(0., 6.)])
        heard = [dict(start=t, end=t + 0.1, pitch=40, heard=[t] * 6)
                 for t in [2., 3., 4., *(10 + n.start for n in notes), 17.]]
        with mock.patch.object(run, "lined_up", return_value=(tab, lambda t: t + 10, 1.)), \
                mock.patch.object(run, "analyze", return_value={"heard": heard}):
            recording = train.heard(SimpleNamespace(id="song~1", artist="A"), "off")
        np.testing.assert_allclose(recording[1], [10 + n.start for n in notes])
        self.assertNotIn((40, train.NOBODY), train.sounds([recording]))

    def test_practice_names_the_strings_of_the_tab_only(self):
        rng = np.random.default_rng(0)
        tab = song(rng)
        known = {(round(t, 1), int(p)): int(s) for t, s, p, _ in tab[1][0][0]}
        start, pitch, length, ear, string, opens = train.band(tab, rng, {})
        self.assertEqual(ear.shape, (len(start), 6))
        self.assertTrue((ear == fingering.FAINT).all())  # nobody lent it a sound
        named = string != train.NOBODY
        self.assertGreater(named.sum(), 20)
        self.assertTrue((~named).any())  # the bass, and notes a transcriber made up
        right = [known.get((round(t, 1), int(p))) == s for t, p, s in zip(start[named], pitch[named], string[named])]
        self.assertGreater(np.mean(right), 0.98)
        self.assertTrue((pitch[named] >= np.array(opens)[string[named]]).all())

    def test_a_sound_needs_three_notes(self):
        ear = np.arange(24, dtype=float).reshape(4, 6)
        heard = (0, None, np.array([60, 60, 60, 64]), None, ear, np.array([3, 3, 3, 5]), None)
        found = train.sounds([heard])
        self.assertEqual(list(found), [(60, 3)])
        self.assertEqual(found[60, 3][0].tolist(), ear[:3].tolist())

if __name__ == "__main__":
    unittest.main()
