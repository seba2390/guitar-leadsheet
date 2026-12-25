import unittest

import numpy as np

from leadsheet.notes import dettato, guitarnet, notechooser


def silence(frames, names):
    return {k: np.zeros((frames, 88), np.float32) for k in names}


def ring(maps, at, pitch, fps, sure=0.9, seconds=0.5):
    """A note of half a second in a network's output."""
    a, k = int(at * fps), pitch - 21
    maps["onset"][a - 1:a + 2, k] = sure / 2, sure, sure / 2
    maps["frame"][a:a + int(seconds * fps), k] = sure
    b = a + int(seconds * fps)
    maps["offset"][b - 1:b + 2, k] = sure / 2, sure, sure / 2


def song(seconds=20):
    net = {**silence(seconds * guitarnet.FPS, ("onset", "offset", "frame")), "velocity": np.full((seconds * guitarnet.FPS, 88), 0.5, np.float32)}
    return net, silence(seconds * dettato.FPS, dettato.MAPS)


class NoteChooser(unittest.TestCase):
    def test_dettatos_notes_start_and_end_where_they_are_heard(self):
        _, band = song()
        ring(band, 2.0, 60, dettato.FPS)
        ring(band, 3.0, 64, dettato.FPS, sure=0.15)  # too faint, unless one asks for faint ones
        (note,) = dettato.notes(band)
        self.assertEqual(note["pitch"], 60)
        self.assertAlmostEqual(note["start"], 2.0, 2)
        self.assertAlmostEqual(note["end"], 2.5, 2)
        self.assertEqual([n["pitch"] for n in dettato.notes(band, 0.08)], [60, 64])

    def test_a_note_heard_twice_is_one_candidate(self):
        net, band = song()
        ring(net, 2.0, 60, guitarnet.FPS)
        ring(band, 2.02, 60, dettato.FPS)
        ring(band, 4.0, 62, dettato.FPS)
        second = [{"start": s, "end": s + 1, "pitch": 65, "amp": 0.6, "guitar": True, "distorted": False} for s in (2.0, 6.0)]
        notes, _ = notechooser.heard_by_all(net, band, second)
        self.assertEqual([(n["pitch"], n["by"]) for n in notes], [(60, 0), (65, 1), (62, 2), (65, 1)])

    def test_every_note_has_its_clues_with_and_without_muscriptor(self):
        net, band = song()
        for t in range(1, 18):
            ring(net, t, 40 + t, guitarnet.FPS)
            ring(band, t + 0.5, 60, dettato.FPS)
        beats = np.arange(0, 20, 0.5)
        for second in (None, [{"start": 3.0, "end": 4.0, "pitch": 43, "amp": 0.6, "guitar": True, "distorted": True}]):
            notes, heard = notechooser.heard_by_all(net, band, second)
            x = notechooser.clues(notes, net, band, second, heard, beats, np.arange(len(beats)) % 4 + 1)
            self.assertEqual(len(x), len(notes))
            self.assertTrue(np.isfinite(x).all())

    def test_the_guitar_alone_tells_its_notes_from_the_pianos(self):
        net, band = song()
        for pitch in (50, 60):
            ring(net, 5.0, pitch, guitarnet.FPS)
        alone = song()
        ring(alone[0], 5.0, 60, guitarnet.FPS)
        notes, heard = notechooser.heard_by_all(net, band, None)
        beats = np.arange(0, 20, 0.5)
        x = [notechooser.clues(notes, net, band, None, heard, beats, np.arange(len(beats)) % 4 + 1, a) for a in (None, (net, band), alone)]
        plain, *x = x
        self.assertTrue((x[0][:, :plain.shape[1]] == plain).all())  # the trees for songs without it read the same clues
        changed = np.abs(x[1] - x[0]).max(1)
        self.assertEqual([n["pitch"] for n in notes], [50, 60])
        self.assertGreater(changed[0], 0.5)
        self.assertLess(changed[1], 0.1)

    def test_the_second_look_sees_the_same_place_in_other_bars(self):
        beats, places = np.arange(0, 40, 0.5), (np.arange(80) + 2) % 4 + 1  # starts on the third beat
        notes = [{"start": 1.0 + 2 * bar + 0.5 * k, "pitch": 40 + 5 * k} for bar in range(16) for k in range(4)]
        notes += [{"start": 9.25, "pitch": 70}]  # once in the song, between two beats
        chance = np.full(len(notes), 0.9)
        chance[8] = 0.2  # hard to hear, but every other bar has it
        x = notechooser.again(notes, chance, beats, places)
        self.assertTrue(np.isfinite(x).all())
        self.assertAlmostEqual(x[8, 1], 0.9, 5)
        self.assertEqual(x[-1, 1], 0.0)

    def test_trees_say_what_scikit_learns_say(self):
        from sklearn.ensemble import HistGradientBoostingClassifier
        rng = np.random.default_rng(0)
        x = rng.normal(size=(600, 5)).astype(np.float32)
        model = HistGradientBoostingClassifier(max_iter=20, early_stopping=False).fit(x, x[:, 0] * x[:, 1] + x[:, 2] > 0)
        np.testing.assert_allclose(notechooser.chances(x, notechooser.packed(model)), model.predict_proba(x)[:, 1], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
