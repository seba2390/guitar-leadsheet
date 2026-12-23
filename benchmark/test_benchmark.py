import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from . import catalog, overview, scores


class Benchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.songs, cls.scores = catalog.load(), scores.load()

    def test_files_are_sound(self):
        self.assertEqual(catalog.problems(self.songs), [])
        self.assertEqual(scores.problems(self.scores), [])

    def test_mistakes_are_found(self):
        s = self.songs[0]
        for wrong in ({"genre": "polka"}, {"meter": "4/5"}, {"key": "H major"}, {"bpm": 0}, {"year": 19},
                      {"split": "train"}, {"tuning": "?"}, {"capo": "2"}, {"part": "?"}, {"id": "A b"}, {"title": ""}):
            self.assertEqual(len(catalog.problems([replace(s, **wrong)])), 1, wrong)
        self.assertEqual(len(catalog.problems([s, s])), 1)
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
            self.assertLess(abs(c["tuning"] - c["heldout"]) / sum(c.values()), 0.1, m)

    def test_overview_is_up_to_date(self):
        self.assertEqual(overview.FILE.read_text(encoding="utf-8"), overview.text(self.songs, self.scores))


if __name__ == "__main__":
    unittest.main()
