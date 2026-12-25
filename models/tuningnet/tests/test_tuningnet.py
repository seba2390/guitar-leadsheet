import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from leadsheet.guitar import tuningfinder, tuningnet
from leadsheet.guitar.tuning import STANDARD
from .. import clues, practice, rules, train, validation, ways

DROP = tuple(int(x) for x in np.add(STANDARD, (-2, 0, 0, 0, 0, 0)))


class Rules(unittest.TestCase):
    def test_what_a_hand_can_play(self):
        self.assertEqual(rules.grip((40, 47, 52), STANDARD)[1:], (0, 2, 1))       # E5: one string open, two pressed at the second fret
        self.assertIsNone(rules.grip((38, 45, 50), STANDARD))                     # nothing sounds below the lowest string
        self.assertEqual(rules.grip((38, 45, 50), DROP)[3], 3)                    # D5: three open strings
        self.assertIsNone(rules.grip((40, 41), STANDARD))                         # both only on the lowest string

    def test_low_notes_rule_a_tuning_out(self):
        start, pitch = np.arange(40) * .5, np.tile([38, 45, 50, 57], 10)
        x = rules.signs(start, pitch)
        at = {(kind, by): k for k, (kind, by, _) in enumerate(tuningfinder.GUITARS)}
        self.assertGreater(x[at["standard", 0], 0], 0)
        self.assertEqual(x[at["drop", 0], 0], 0)
        self.assertGreater(x[at["drop", 0], 1], x[at["standard", -3], 1])


class Ways(unittest.TestCase):
    def test_rare_tunings_come_after_the_known(self):
        self.assertEqual(len(ways.WAYS), len(ways.USUAL))
        self.assertAlmostEqual(float(np.exp(ways.USUAL).sum()), 1, 2)
        self.assertEqual([tuple(o) for o in ways.WAYS[:ways.KNOWN]], [tuple(g.open) for _, _, g in tuningfinder.GUITARS])
        says = ways.finder(np.log(np.full(ways.KNOWN, 1 / ways.KNOWN)))
        self.assertLess(says[ways.KNOWN:].max(), says[:ways.KNOWN].min())


class Networks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_wider_judge_keeps_32_channels_per_head(self):
        for width, heads in ((192, 6), (256, 8)):
            net = tuningnet.Judge(width, layers=1)
            self.assertEqual(net.blocks[0].heads, heads)
            self.assertEqual(len(net.turns), 16)
        with self.assertRaises(ValueError):
            tuningnet.Judge(256, heads=6)

    def test_the_judge_only_sees_how_notes_lie(self):
        """A whole guitar tuned down, and its notes with it, looks the same."""
        net = tuningnet.Judge(width=48, layers=2, heads=2).eval()
        time, pitch = torch.arange(30.)[None] * .2, torch.randint(40, 70, (1, 30))
        note, heard = torch.randn(1, 30, 4 + tuningnet.SIGNS), torch.randn(1, 30, 6, tuningnet.FRETS)
        there, opens = torch.ones(1, 30, dtype=torch.bool), torch.tensor([[STANDARD, DROP]])
        a, strings = net(time, pitch, note, heard, there, opens)
        b, _ = net(time, pitch - 3, note, heard, there, opens - 3)
        self.assertEqual((a.shape, strings.shape), ((1, 2), (1, 2, 30, 7)))
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        self.assertGreater(abs(a[0, 0] - a[0, 1]).item(), 0)

    def test_the_judge_overlooks_what_is_not_there(self):
        net = tuningnet.Judge(width=48, layers=2, heads=2).eval()
        x = [torch.arange(20.)[None], torch.randint(40, 70, (1, 20)), torch.randn(1, 20, 4 + tuningnet.SIGNS), torch.randn(1, 20, 6, tuningnet.FRETS)]
        there = torch.arange(20)[None] < 12
        opens = torch.tensor([[STANDARD]])
        a = net(*x, there, opens)[0]
        x[1][:, 12:] = 50
        torch.testing.assert_close(a, net(*x, there, opens)[0], atol=1e-4, rtol=1e-4)

    def test_the_ear_only_says_what_is_possible(self):
        net = tuningnet.Ear(sound=False).eval()
        out = net(None, None, None, torch.zeros(2, 61), torch.tensor([40, 64]))
        on = torch.softmax(out.flatten(1), 1).view(2, 6, tuningnet.FRETS)
        self.assertLess(on[0, 5].sum(), 1e-6)            # a low E is on no thin string
        self.assertAlmostEqual(on[1].sum().item(), 1, 4)


class Lenders(unittest.TestCase):
    def test_notes_borrow_from_the_same_string_and_fret(self):
        many = 60
        string = np.arange(many) % 6
        fret = np.arange(many) % 5
        rows = np.c_[np.arange(many), np.arange(many) + .3, np.array(STANDARD)[string] + fret, np.full(many, .8)]
        song = dict(rows=rows, string=string, opens=np.array(STANDARD), low=np.zeros((many, 11), np.float32), whose=np.full((many, 2), .5, np.float32),
                    ear=(string * 100 + fret).astype(np.float32)[:, None, None] * np.ones((1, 6, tuningnet.FRETS), np.float32))
        lenders = practice.Lenders([song], "cpu")
        s, f = torch.tensor([[1, 4, 2]]), torch.tensor([[2, 0, 9]])
        got, about = lenders.lend(torch.tensor([[True, True, True]]), s, f, torch.tensor([[47, 59, 59]]))
        self.assertEqual(got[0, :2, 0, 0].tolist(), [102, 400])      # whatever the string is tuned to
        self.assertEqual(got[0, 2].abs().sum().item(), 0)            # nobody played that
        self.assertEqual(about.shape[-1], 1 + tuningnet.SIGNS)


class Training(unittest.TestCase):
    def test_validation_never_reads_test_or_unconfirmed_recordings(self):
        songs = [SimpleNamespace(id=str(i), split=split, traits="file")
                 for i, split in enumerate(("train", "test", "validation", "validation"))]
        links = {s.id: {"confidence": "confirmed"} for s in songs[:3]}
        with patch.object(validation.catalog, "load", return_value=songs), \
                patch.object(validation.recordings, "links", return_value=links), \
                patch.object(validation.recordings, "audio_of", return_value=True) as audio:
            self.assertEqual(validation.available(), [songs[2]])
            audio.assert_called_once_with("2")

    def test_full_fit_keeps_fold_predictions_intact(self):
        with TemporaryDirectory() as tmp, patch.object(train, "RUNS", Path(tmp)), \
                patch.object(train.vote, "songs", return_value=[{"fold": 1}]), \
                patch.object(train.vote, "heard", return_value=np.ones((1, 6, 20))), \
                patch.object(torch, "set_float32_matmul_precision"), \
                patch.object(train, "learn", return_value=torch.nn.Linear(1, 1)) as learn, \
                patch("sys.argv", ["train", "trial", "--all"]):
            folder = Path(tmp) / "trial"
            folder.mkdir()
            setup = '{"ear":"blind","steps":5,"batch":32,"pace":0.001,"real":4,"size":[256,5],"drop":0.1,"deaf":false}'
            (folder / "setup.json").write_text(setup)
            train.main()
            self.assertEqual(learn.call_args.args[:2], ("trial", None))
            self.assertEqual(learn.call_args.args[3:5], (5, 32))
            self.assertEqual((folder / "setup.json").read_text(), setup)
            self.assertEqual({p.name for p in folder.iterdir()}, {"setup.json", "all.pt"})

    def test_feature_scale_is_learned_without_the_held_out_artist(self):
        songs = [dict(fold=k, opens=ways.WAYS[0]) for k in range(train.FOLDS)]
        songs.append(dict(fold=0, opens=ways.WAYS[1]))
        features = np.tile([[[1.], [0.]]], (len(songs), 1, 1))
        usual = np.zeros(features.shape[:2])
        before = rules.crossed(features, songs, usual)[0][0]
        features[-1] *= 1000
        after = rules.crossed(features, songs, usual)[0][0]
        np.testing.assert_allclose(before, after)
        self.assertGreater(after[0], after[1])

    def test_real_tabs_extend_practice_without_sampling_the_held_out_artist(self):
        with TemporaryDirectory() as tmp, patch.object(practice, "FILE", Path(tmp) / "synth.npz"), \
                patch.object(practice, "REAL", Path(tmp) / "real.npz"):
            notes = np.arange(30, dtype=np.float32).reshape(6, 5)
            np.savez(practice.FILE, notes=notes[:3], at=[0, 3], kinds=[0])
            np.savez(practice.REAL, notes=notes[3:], at=[0, 1, 3], opens=[STANDARD, DROP], folds=[1, 2])
            plain = practice.Passages(None, "cpu")
            mixed = practice.Passages(None, "cpu", fold=1)
            torch.testing.assert_close(plain.notes, torch.from_numpy(notes[:3]))
            torch.testing.assert_close(mixed.notes, torch.from_numpy(notes))
            self.assertEqual(mixed.at.tolist(), [0, 3, 4, 6])
            self.assertEqual(mixed.opens.tolist(), list(map(list, (STANDARD, STANDARD, DROP))))
            torch.testing.assert_close(mixed.weight, torch.tensor([1 - practice.TABS, 0., practice.TABS]))

    def test_score_needs_every_song_in_its_own_fold(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            songs = [dict(id=str(k), fold=k) for k in range(train.FOLDS)]
            part = np.zeros((1, len(ways.WAYS)))
            for k in range(train.FOLDS):
                np.savez(folder / f"fold{k}.npz", **{str(k): part})
            for wrong in ({}, {"1": part}, {"0": part + np.nan}):
                np.savez(folder / "fold0.npz", **wrong)
                with self.assertRaises(ValueError):
                    train.collect(folder, songs)
                self.assertFalse((folder / "says.npz").exists())
            np.savez(folder / "fold0.npz", **{"0": part})
            train.collect(folder, songs)
            with np.load(folder / "says.npz") as f:
                self.assertEqual(set(f.files), {d["id"] for d in songs})


class Clues(unittest.TestCase):
    def test_open_strings_stand_out_in_the_histogram(self):
        pitch = np.r_[np.repeat(np.add(STANDARD, -1), 12), np.arange(45, 75)]
        rows = np.c_[np.arange(len(pitch)), np.arange(len(pitch)) + .5, pitch, np.full(len(pitch), .9)]
        x = clues.histogram({"rows": rows})
        best = ways.WAYS[int(x[:, 1].argmax())]
        self.assertEqual(tuple(best), tuple(np.add(STANDARD, -1)))



class Saving(unittest.TestCase):
    def test_held_out_calibration_does_not_mix_in_other_folds_listeners(self):
        from models.tuningnet import save
        songs = [dict(id=str(k), fold=k) for k in range(train.FOLDS)]
        folds = [dict(ids=[s["id"] for s in songs],
                      **{name: np.full((len(songs), 1), k) for name in ("finder", "judge", *tuningnet.CLUES)})
                 for k in range(train.FOLDS)]
        with patch.object(save.validation, "fit_features", return_value=np.zeros(sum(tuningnet.CLUES.values()) + 2)) as fit:
            save.calibration(songs, folds, 2)
            training, features = fit.call_args.args
            self.assertEqual([d["fold"] for d in training], [0, 1, 3, 4])
            self.assertTrue(all(d["finder"][0] == 2 for d in training))
            for x in features:
                self.assertEqual(x[:, 0].tolist(), [2] * 4)
            save.calibration(songs, folds, None)
            for x in fit.call_args.args[1]:
                self.assertEqual(x[:, 0].tolist(), list(range(train.FOLDS)))

    def test_the_weights_come_apart_as_the_engine_reads_them(self):
        from models.tuningnet import save
        n = sum(tuningnet.CLUES.values())
        counts = save.parted(np.arange(n + 2))
        self.assertEqual((float(counts["judge"]), float(counts["usual"])), (0, n + 1))
        self.assertEqual([x for name in tuningnet.CLUES for x in counts[name].tolist()], list(range(1, n + 1)))

if __name__ == "__main__":
    unittest.main()
