import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

from . import catalog, overview, scores


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.songs, cls.scores = catalog.load(), scores.load()

    def test_files_are_sound(self):
        self.assertEqual(catalog.problems(self.songs), [])
        self.assertEqual(scores.problems(self.scores), [])
        self.assertLessEqual(set(scores.songs()), {s.id for s in self.songs if s.split != "test"})

    def test_mistakes_are_found(self):
        s = self.songs[0]
        for wrong in ({"genre": "polka"}, {"meter": "4/5"}, {"key": "H major"}, {"bpm": 0}, {"year": 19},
                      {"split": "tuning"}, {"tuning": "?"}, {"capo": "2"}, {"part": "?"}, {"id": "A b"}, {"title": ""}):
            self.assertEqual(len(catalog.problems([replace(s, **wrong)])), 1, wrong)
        self.assertEqual(len(catalog.problems([s, s])), 1)
        both = [replace(s, split="train"), replace(s, id="another-song", split="validation")]
        self.assertEqual(catalog.problems(both), [f"{s.artist}: in both train and validation"])
        r = self.scores[0]
        for wrong in ({"value": 101.0}, {"metric": "?"}, {"date": "yesterday"}):
            self.assertEqual(len(scores.problems([replace(r, **wrong)])), 1, wrong)

    def test_saving_keeps_everything(self):
        with tempfile.TemporaryDirectory() as d:
            catalog.save(self.songs, Path(d) / "songs.csv")
            self.assertEqual(catalog.load(Path(d) / "songs.csv"), self.songs)

    def test_genres_are_even_and_splits_balanced(self):
        even = [s for s in self.songs if s.part == "even"]
        genres = Counter(s.genre for s in even)
        self.assertLess(max(genres.values()) / min(genres[g] for g in catalog.GENRES), 1.1)
        for m in catalog.METER_CLASSES:
            c = Counter(s.split for s in even if s.meter_class == m)
            self.assertLess(abs(c["train"] + c["validation"] - c["test"]) / sum(c.values()), 0.1, m)
            self.assertAlmostEqual(c["validation"] / (c["train"] + c["validation"]), 0.2, delta=0.05, msg=m)

    def test_models_learn_from_train_songs_only(self):
        split = {s.id: s.split for s in self.songs}
        for model, ids in catalog.learned().items():
            self.assertEqual([i for i in ids if split.get(i, "train") != "train"], [], model)
        some = {k: next(s for s in self.songs if s.split == k) for k in catalog.SPLITS}
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "learned.json"
            self.assertEqual(catalog.learned(file), {})
            catalog.keep_learned("note_model", [some["train"]], file)
            catalog.keep_learned("key_weights", [some["train"]], file)
            self.assertEqual(catalog.learned(file), {k: [some["train"].id] for k in ("note_model", "key_weights")})
            for k in ("validation", "test"):
                self.assertRaises(ValueError, catalog.keep_learned, "note_model", [some[k]], file)

    def test_which_models_score_a_song(self):
        from . import run
        some = {k: next(s for s in self.songs if s.split == k) for k in catalog.SPLITS}
        all_of_them = set(run.unseen("anyone"))
        for learned, left in (({}, all_of_them), ({"note_model": ["a-song"]}, all_of_them - {"note_model"})):
            with mock.patch.object(catalog, "learned", lambda: learned):
                self.assertEqual(set(run.models(some["train"])), all_of_them)
                self.assertEqual(set(run.models(some["validation"])), left)
                self.assertEqual(run.models(some["test"]), {})

    def test_songs_can_be_played_in_open_tunings(self):
        """To practise on: the same rhythm, with the chords as they lie in the other tuning."""
        import numpy as np
        from leadsheet import tuningfinder
        from leadsheet.tuning import STANDARD
        from . import train_tuning
        kinds = list(tuningfinder.KINDS)
        dadgad, open_g = (train_tuning.shapes(kinds.index(k)) for k in ("DADGAD", "open G"))
        self.assertIn([38, 45, 50, 55, 57, 62], dadgad[2, 2][0].tolist())        # D5: all strings open
        self.assertTrue(any(s[1:] == [43, 50, 55, 59, 62] for s in open_g[7, 0][0].tolist()))  # G, the same
        chords = ([48, 52, 55, 60, 64], [43, 47, 50, 55, 59, 67])
        notes = np.array([(k + 0.0, 5 - n, p, 0.9) for k in range(40) for n, p in enumerate(reversed(chords[k // 4 % 2]))], np.float32)
        player = train_tuning.Player()
        for kind, steps in enumerate(train_tuning.STEPS):
            played, _ = player(np.random.default_rng(kind), notes, kind)
            self.assertEqual(set(played[:, 0]), set(notes[:, 0]))
            self.assertGreaterEqual(played[:, 2].min(), STANDARD[0] + steps[0])

    def test_what_counts_is_learned_from_songs(self):
        """Songs in which only the lowest notes give the tuning away: they count more than at first."""
        import numpy as np
        from leadsheet import tuningfinder
        from . import train_tuning
        rng, songs = np.random.default_rng(0), []
        for k in range(60):
            opens = train_tuning.OPENS[(5, 18, 4)[k % 3]]  # E, D and Eb at the bottom
            count = np.zeros(tuningfinder.HIGH)
            count[opens[0]] = 60
            songs.append({"opens": opens, "says": np.zeros(len(train_tuning.OPENS)), "song": rng.normal(size=6),
                          "strings": tuningfinder.strings_heard(count, 1000)})
        mix = train_tuning.learn_mix(songs)
        right = [train_tuning.OPENS[int(tuningfinder.weigh(s["says"], s["strings"], s["song"], mix).argmax())] == s["opens"] for s in songs]
        self.assertGreater(np.mean(right), 0.95)

    def test_songs_picked_for_their_tuning_dont_make_it_common(self):
        import numpy as np
        from leadsheet import tuningfinder
        from . import train_tuning
        rng = np.random.default_rng(0)
        def song(kind, part):
            return {"opens": train_tuning.OPENS[kind], "part": part, "says": np.zeros(len(train_tuning.OPENS)),
                    "song": rng.normal(size=6), "strings": np.zeros((4, len(train_tuning.OPENS)))}

        def drop(part):
            """How likely a drop tuning is for a song that gives nothing away."""
            songs = [song(5, "even") for _ in range(30)] + [song(18, part) for _ in range(60)]
            s = tuningfinder.weigh(*(np.zeros_like(songs[0][k]) for k in ("says", "strings", "song")), train_tuning.learn_mix(songs))
            return np.exp(s - np.logaddexp.reduce(s))[tuningfinder.GROUPS[:, 3] == 1].sum()

        self.assertGreater(drop("even"), 0.5)
        self.assertLess(drop("tuned"), 0.15)

    def test_overview_is_up_to_date(self):
        self.assertEqual(overview.FILE.read_text(encoding="utf-8"), overview.text(self.songs, self.scores))
        self.assertEqual(overview.PROGRESS.read_text(encoding="utf-8"), overview.progress(self.scores))
        for k in catalog.SPLITS:
            self.assertEqual(overview.statistics_file(k).read_text(encoding="utf-8"), overview.statistics(k, self.songs), k)


if __name__ == "__main__":
    unittest.main()
