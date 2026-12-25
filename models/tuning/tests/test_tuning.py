import unittest

import numpy as np

from leadsheet.guitar import tuningfinder
from leadsheet.guitar.tuning import STANDARD
from .. import train as tuning


class Tuning(unittest.TestCase):
    def test_songs_can_be_played_in_open_tunings(self):
        """To practise on: the same rhythm, with the chords as they lie in the other tuning."""
        kinds = list(tuningfinder.KINDS)
        dadgad, open_g = (tuning.shapes(kinds.index(k)) for k in ("DADGAD", "open G"))
        self.assertIn([38, 45, 50, 55, 57, 62], dadgad[2, 2][0].tolist())        # D5: all strings open
        self.assertTrue(any(s[1:] == [43, 50, 55, 59, 62] for s in open_g[7, 0][0].tolist()))  # G, the same
        chords = ([48, 52, 55, 60, 64], [43, 47, 50, 55, 59, 67])
        notes = np.array([(k + 0.0, 5 - n, p, 0.9) for k in range(40) for n, p in enumerate(reversed(chords[k // 4 % 2]))], np.float32)
        player = tuning.Player()
        for kind, steps in enumerate(tuning.STEPS):
            played, _ = player(np.random.default_rng(kind), notes, kind)
            self.assertEqual(set(played[:, 0]), set(notes[:, 0]))
            self.assertGreaterEqual(played[:, 2].min(), STANDARD[0] + steps[0])

    def test_what_counts_is_learned_from_songs(self):
        """Songs in which only the lowest notes give the tuning away: they count more than at first."""
        rng, songs = np.random.default_rng(0), []
        for k in range(60):
            opens = tuning.OPENS[(5, 18, 4)[k % 3]]  # E, D and Eb at the bottom
            count = np.zeros(tuningfinder.HIGH)
            count[opens[0]] = 60
            songs.append({"opens": opens, "says": np.zeros(len(tuning.OPENS)), "song": rng.normal(size=6),
                          "strings": tuningfinder.strings_heard(count, 1000)})
        mix = tuning.learn_mix(songs)
        right = [tuning.OPENS[int(tuningfinder.weigh(s["says"], s["strings"], s["song"], mix).argmax())] == s["opens"] for s in songs]
        self.assertGreater(np.mean(right), 0.95)

    def test_songs_picked_for_their_tuning_dont_make_it_common(self):
        rng = np.random.default_rng(0)
        def song(kind, part):
            return {"opens": tuning.OPENS[kind], "part": part, "says": np.zeros(len(tuning.OPENS)),
                    "song": rng.normal(size=6), "strings": np.zeros((4, len(tuning.OPENS)))}

        def drop(part):
            """How likely a drop tuning is for a song that gives nothing away."""
            songs = [song(5, "even") for _ in range(30)] + [song(18, part) for _ in range(60)]
            s = tuningfinder.weigh(*(np.zeros_like(songs[0][k]) for k in ("says", "strings", "song")), tuning.learn_mix(songs))
            return np.exp(s - np.logaddexp.reduce(s))[tuningfinder.GROUPS[:, 3] == 1].sum()

        self.assertGreater(drop("even"), 0.5)
        self.assertLess(drop("tuned"), 0.15)


if __name__ == "__main__":
    unittest.main()
