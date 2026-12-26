import unittest

import numpy as np

from leadsheet.guitar import shapenet, tab, tuning, voicing

C, G = [None, 3, 2, 0, 1, 0], [3, 2, 0, 0, 0, 3]


def strum(shape, start, length=2.0):
    return [{"start": start, "end": start + length, "pitch": int(tuning.STANDARD[k] + f), "string": k, "fret": f}
            for k, f in enumerate(shape) if f is not None]


def chord(start, root, shape, length=2.0):
    return {"start": start, "end": start + length, "root": root, "quality": "", "shape": shape}


class Voicing(unittest.TestCase):
    def setUp(self):
        self.segs = [chord(0, 0, C), chord(2, 7, G), chord(4, 0, C)]
        self.notes = strum(C, 0) + strum(G, 2) + strum(C, 4)[:2]  # the last C is only half heard
        times = np.arange(600) / 100
        self.guitar = {"times": times, "note": np.zeros((600, 88)), "onset": np.zeros((600, 88))}

    def test_clues_look_at_the_chords_other_places(self):
        x, ask = voicing.clues(self.segs, self.notes, self.guitar)
        self.assertEqual(x.shape[:2], (3, len(voicing.PITCHES)))
        self.assertTrue(np.isfinite(x).all())
        high_e = 64 - voicing.LOW
        self.assertTrue(ask[2, high_e])   # not heard there, but in the first C
        self.assertFalse(ask[1, 48 - voicing.LOW])  # G has no low C, here or elsewhere

    def test_a_string_below_all_that_is_looked_at(self):
        """a guitar in C: the first frets of its lowest string are below the lowest pitch"""
        frets = [np.full((6, 21), .1) for _ in self.segs]
        for f in frets:
            f[0, 1 + 5] = .9     # the lowest string, fifth fret
        opens = (voicing.LOW - 4, 41, 48, 53, 60, 65)
        x, _ = voicing.clues([{**s, "shape": (0, *s["shape"][1:])} for s in self.segs], self.notes, self.guitar, frets, opens)
        heard = next(k for k in range(x.shape[2]) if np.allclose(x[:, 1, k], .9))
        self.assertTrue(np.allclose(x[:, 0, heard], .1))

    def test_a_plain_strum_is_read_as_it_is(self):
        faint = [{**n, "conf": 0.9} for n in self.notes]
        for n in self.notes:
            t = slice(int(n["start"] * 100), int(n["end"] * 100))
            self.guitar["note"][t, n["pitch"] - 21] = 0.9
        got = voicing.choose(self.segs, self.notes, faint, self.guitar)
        self.assertEqual(got, [C, G, C])

    def test_the_net_reads_a_song_of_any_length(self):
        net = shapenet.load()
        for chords in (1, shapenet.TOGETHER, shapenet.TOGETHER + 5):
            frets, chance = shapenet.likely(np.zeros((chords, shapenet.CLUES), np.float32), net, 8)
            self.assertEqual(frets.shape, (chords, 8, 6))
            self.assertTrue((np.diff(chance, axis=1) <= 1e-5).all())

    def test_ringing_open_chord_on_a_retuned_guitar(self):
        strings = (40, 47, 52, 56, 59, 64)
        p = np.zeros((17, len(voicing.PITCHES)))
        p[:, np.array(strings) - voicing.LOW] = .99
        np.testing.assert_array_equal(voicing._alternate(p, strings), np.zeros((17, 6)))

    def test_paired_strings_cannot_double_the_support_for_a_pitch(self):
        strings = (38, 45, 50, 50, 62, 62)
        frets, mask, _ = voicing.playable(strings)
        open_chord, = mask[(frets == 0).all(1)]
        self.assertEqual(open_chord.sum(), 4)

    def test_nothing_heard(self):
        self.assertEqual(voicing.choose(self.segs, [], [], self.guitar), [])


class Placing(unittest.TestCase):
    def test_one_note_to_a_string(self):
        notes = [{"start": 0.0, "end": 1.0, "pitch": p} for p in (64, 59)]
        costs = np.array([[9, 9, 9, 9, 1, 2], [9, 9, 9, 9, 0.1, 9]], float)
        got = {n["pitch"]: (n["string"], n["fret"]) for n in tab.place(notes, costs)}
        self.assertEqual(got, {64: (5, 0), 59: (4, 0)})  # both like the B string: the one that needs it has it

    def test_off_the_neck(self):
        self.assertEqual(tab.place([{"start": 0.0, "end": 1.0, "pitch": 30}], np.zeros((1, 6))), [])
        self.assertEqual(tab.place([], np.zeros((0, 6))), [])


if __name__ == "__main__":
    unittest.main()
