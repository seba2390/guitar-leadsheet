import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from .. import found, reader


def a_song(n=300, seed=0, off=(0,) * 6):
    """As reader.heard gives one: what was heard is the note's own number, so that a loan can be traced."""
    rng = np.random.default_rng(seed)
    string, fret = rng.integers(6, size=n), rng.integers(0, 8, size=n)
    sound = np.zeros((n, 6, 5), np.float32)
    sound[..., 0] = (np.arange(n) + 1000 * seed)[:, None]
    return dict(time=np.arange(n) * 0.2, pitch=reader.STANDARD[string] + fret, string=string, sound=sound,
                about=np.ones((n, 5), np.float32), off=np.array(off), order=np.arange(n))


class Loans(unittest.TestCase):
    def test_reader_eligibility_follows_its_own_upstream_transcription(self):
        parts = [mock.Mock(id=i, artist="A") for i in ("song~1", "song~2")]
        with tempfile.TemporaryDirectory() as d, mock.patch.object(found, "FOLDER", Path(d)), \
                mock.patch.object(found.catalog, "lessons", return_value=parts):
            (Path(d) / "fold2").mkdir()
            (Path(d) / "song~1.npz").touch()
            (Path(d) / "fold2" / "song~2.npz").touch()
            self.assertEqual(found.known(2), {"song~2": "A"})
            self.assertEqual(found.known(), {"song~1": "A"})

    def test_a_note_borrows_from_its_own_string_and_pitch(self):
        torch.manual_seed(0)
        songs = [a_song(seed=0), a_song(seed=1), a_song(seed=2, off=(-2, 0, 0, 0, 0, 0))]
        lenders = reader.Lenders(songs, "cpu")
        self.assertEqual(lenders.songs, 2)  # the one in another tuning lends nothing
        string = torch.randint(6, (4, 200))
        pitch = torch.as_tensor(reader.STANDARD)[string] + torch.randint(0, 12, (4, 200))
        sound, about, there = lenders.lend(string, pitch)
        fret = pitch - torch.as_tensor(reader.STANDARD)[string]
        self.assertFalse(there[fret >= 8].any())
        self.assertGreater(there[fret < 8].float().mean(), 0.95)
        for number, s, p in zip(sound[there][:, 0, 0].long().tolist(), string[there].tolist(), pitch[there].tolist()):
            song = songs[number // 1000]
            self.assertEqual((song["string"][number % 1000], song["pitch"][number % 1000]), (s, p))

    def test_someone_elses_note_borrows_from_someone_elses(self):
        song = a_song()
        song["string"] = np.where(np.arange(300) % 2, found.NOBODY, song["string"])
        lenders = reader.Lenders([song], "cpu")
        pitch = torch.from_numpy(song["pitch"][1::2])[None]
        sound, _, there = lenders.lend(torch.full_like(pitch, found.NOBODY), pitch)
        self.assertTrue(there.all())
        self.assertTrue((sound[..., 0, 0].long() % 2 == 1).all())


class Reading(unittest.TestCase):
    def test_a_phrase_that_comes_back_shares_what_was_heard(self):
        pitch = torch.tensor([[60, 62, 64, 65, 67, 50, 60, 62, 64, 65, 67, 64]])
        n = pitch.shape[1]
        sound = torch.zeros(1, n, 6, 1)
        sound[0, 2, 4, 0], sound[0, 8, 4, 0] = 1., 3.
        *_, ear, can = reader.told(torch.arange(n)[None] * 0.2, pitch, sound, torch.ones(1, n, 2), torch.ones(1, n, dtype=torch.bool),
                                   torch.zeros(1, 6, dtype=torch.long))
        self.assertAlmostEqual(float(ear[0, 2, 6 + 4]), 4 / 3, places=2)   # of the pitch: three notes
        self.assertAlmostEqual(float(ear[0, 2, 12 + 4]), 2, places=2)      # of the phrase: two
        self.assertAlmostEqual(float(ear[0, 11, 12 + 4]), 0, places=2)     # the third is in another one
        self.assertEqual(can[0, 5].tolist(), [True, True, True, False, False, False])

    def test_answers_come_in_the_songs_order_and_can_be_played(self):
        torch.manual_seed(0)
        net, song = reader.Reader(5, wide=64, layers=1).eval(), a_song(700)
        song["sound"] = song["sound"] / 1000
        plain, whose = reader.says(net, song, "cpu", window=256)
        turned, _ = reader.says(net, {**song, "order": np.arange(700)[::-1]}, "cpu", window=256)
        np.testing.assert_allclose(plain, turned[::-1])
        self.assertTrue(((whose > 0) & (whose < 1)).all())
        self.assertTrue((song["pitch"] >= reader.STANDARD[plain.argmax(1)]).all())

    def test_learns_from_loans_and_from_our_own(self):
        songs = [a_song(seed=s) for s in range(2)]
        for s in songs:
            s["sound"] = np.eye(6, dtype=np.float32)[s["string"]][..., None].repeat(5, 2)
        torch.manual_seed(0)
        net = reader.Reader(5, wide=64, layers=1, drop=0.)
        before = (reader.says(net.eval(), songs[0], "cpu")[0].argmax(1) == songs[0]["string"]).mean()
        reader.learn(net, [reader.from_ours(songs, "cpu")], 40, 3e-3, where="cpu")
        after = (reader.says(net, songs[0], "cpu")[0].argmax(1) == songs[0]["string"]).mean()
        self.assertGreater(after, max(before, 0.9))

    def test_how_often_the_guitarists_notes_come_first(self):
        own = np.array([True, True, False, False])
        self.assertEqual(found.sure(np.array([.9, .8, .2, .1]), own), 1)
        self.assertEqual(found.sure(np.array([.9, .1, .8, .2]), own), .5)


if __name__ == "__main__":
    unittest.main()
