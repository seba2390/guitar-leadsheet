import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

from .. import catalog, overview, scores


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
            learned = c["train"] + c["validation"]  # a tab can correct the meter, and the song keeps its split: two songs are no matter
            self.assertAlmostEqual(c["validation"], 0.2 * learned, delta=max(0.05 * learned, 2), msg=m)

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
        from .. import run
        some = {k: next(s for s in self.songs if s.split == k) for k in catalog.SPLITS}
        all_of_them = set(run.unseen("anyone"))
        for learned, left in (({}, all_of_them), ({"note_model": ["a-song"]}, all_of_them - {"note_model"})):
            with mock.patch.object(catalog, "learned", lambda: learned):
                self.assertEqual(set(run.models(some["train"])), all_of_them)
                self.assertEqual(set(run.models(some["validation"])), left)
                self.assertEqual(run.models(some["test"]), {})

    def test_overview_is_up_to_date(self):
        self.assertEqual(overview.FILE.read_text(encoding="utf-8"), overview.text(self.songs, self.scores))
        self.assertEqual(overview.PROGRESS.read_text(encoding="utf-8"), overview.progress(self.scores))
        for k in catalog.SPLITS:
            self.assertEqual(overview.statistics_file(k).read_text(encoding="utf-8"), overview.statistics(k, self.songs), k)


if __name__ == "__main__":
    unittest.main()
