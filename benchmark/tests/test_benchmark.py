import json
import tempfile
import unittest
from xml.etree import ElementTree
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
            self.assertEqual(catalog.listed(Path(d) / "songs.csv"), self.songs)

    def test_every_song_has_been_taken_in(self):
        self.assertEqual([s.id for s in self.songs if s.traits != "file"], [])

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

    def test_progress_compares_the_rerun_not_the_old_benchmark(self):
        rows = [scores.Score("2026-12-26", version, metric, value)
                for version, value in [("0.1.9-candidate", 75.), ("0.1.7", 90.), ("0.1.7-rerun", 60.),
                                       ("0.1.3-control", 45.), ("0.1.8", 70.)]
                for metric in overview.SHOWN]
        chart = ElementTree.fromstring(overview.progress(rows))
        labels = list(chart.itertext())
        self.assertIn("0.1.9 candidate", labels)
        self.assertIn("45.0%", labels)
        self.assertIn("+15.0 pt", labels)
        self.assertNotIn("90.0%", labels)
        released = overview.progress([s for s in rows if not s.version.endswith("-candidate")])
        self.assertIn("+10.0 pt", released)

    def test_preview_uses_the_frozen_subset_and_is_superseded_by_a_release(self):
        from .. import run
        with tempfile.TemporaryDirectory() as d, mock.patch.object(run, "RESULTS", Path(d)), \
                mock.patch.object(run, "__file__", str(Path(d) / "run.py")), mock.patch.object(scores, "save") as save:
            path = Path(d) / "trial.json"
            frozen = set(scores.songs())
            rows = {s.id: {"scores": {"tuning": float(s.id in frozen)}} for s in self.songs if s.split != "test"}
            path.write_text(json.dumps({"songs": {k: v for k, v in rows.items() if k in frozen}}))
            with self.assertRaises(ValueError):
                run.record("trial", "1.0.0-candidate")
            path.write_text(json.dumps({"songs": rows}))
            run.record("trial", "1.0.0-candidate")
            preview = save.call_args.args[0]
            self.assertEqual([s.value for s in preview if s.version == "1.0.0-candidate"], [100.])
            with mock.patch.object(scores, "load", return_value=preview):
                run.record("trial", "1.0.0")
            self.assertNotIn("1.0.0-candidate", {s.version for s in save.call_args.args[0]})

    def test_overview_is_up_to_date(self):
        self.assertEqual(overview.FILE.read_text(encoding="utf-8"), overview.text(self.songs, self.scores))
        self.assertEqual(overview.PROGRESS.read_text(encoding="utf-8"), overview.progress(self.scores))
        for k in catalog.SPLITS:
            self.assertEqual(overview.statistics_file(k).read_text(encoding="utf-8"), overview.statistics(k, self.songs), k)


if __name__ == "__main__":
    unittest.main()
