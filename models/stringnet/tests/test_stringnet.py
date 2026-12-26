import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from experiments.string_sound.transcribed import learnable
from ...fingering.train import unseen
from .. import band, clips, compare, data, made, model, songs, train


def a_note(string=1, fret=3, at=0.5, seconds=1.5, seed=0):
    rng = np.random.default_rng(seed)
    return made.note(made.guitar(rng, standard=True), string, fret, int(seconds * clips.RATE), int(at * clips.RATE), rng)


def some_clips(n, artists, rng):
    """Clips as songs.save keeps them, with nothing in the pictures."""
    out = []
    for i in range(n):
        string, fret = int(rng.integers(6)), int(rng.integers(0, 12))
        out.append({"song": f"song{i % len(artists)}", "artist": artists[i % len(artists)], "P": np.zeros((8, 24, 21), np.float16),
                    "M": np.zeros((3, 48), np.float16), "O": np.zeros((24, 21), np.float16), "near": np.zeros(61, np.float16),
                    "pitch": int(made.STANDARD[string]) + fret, "string": string, "fret": fret, "capo": 0, "tuning": made.STANDARD, "program": 27, "n": 1})
    return out


class Clips(unittest.TestCase):
    def test_the_whole_picture_must_fit_in_one_aligned_passage(self):
        starts = [3.1, 3.4, 6.4, 6.9, 8.0, 9.4]
        keep = songs.inside([(0, 2), (3, 5)], lambda t: 3 + 2 * t, starts)
        self.assertEqual(keep.tolist(), [False, True, True, False, False, True])

    def test_finds_the_attack(self):
        sound, midi = a_note(at=0.5)
        at, rise = clips.attack(sound, 0.45, midi)
        self.assertAlmostEqual(at, 0.5, delta=0.03)
        self.assertGreater(rise, 4)

    def test_a_clip_is_loud_where_the_note_is(self):
        sound, midi = a_note()
        picture, envelope, known = clips.clip(sound, 0.5, midi)
        self.assertEqual((picture.shape, envelope.shape), ((8, 24, 21), (3, 48)))
        self.assertGreater(picture[4, 0].max(), picture[0, 0].max() + 0.3)  # nothing before the attack
        self.assertGreater(known["share"], 0.5)
        self.assertGreater(clips.clearness(sound, 0.5, midi, []), 1)
        self.assertLess(clips.clearness(sound, 0.5, midi + 1, []), 1)

    def test_overtones_that_fall_together(self):
        over = clips.overlap(45, [57])  # an octave above: every other overtone
        self.assertGreater(over[1].max(), 0.9)
        self.assertLess(over[0].max(), 0.01)
        self.assertEqual(clips.overlap(45, []).sum(), 0)
        self.assertEqual(np.flatnonzero(clips.neighbours(45, [57, 40])).tolist(), [25, 42])


class Net(unittest.TestCase):
    def test_never_a_string_that_cannot_play_it(self):
        net, midi = model.StringNet().eval(), torch.tensor([42, 64])
        fret = midi[:, None] - torch.tensor(made.STANDARD)
        with torch.no_grad():
            said = torch.softmax(net(torch.rand(2, 8, 24, 21), torch.rand(2, 3, 48), torch.zeros(2, 24, 21), torch.zeros(2, 61), midi, fret), 1)
        self.assertAlmostEqual(float(said[0, 0]), 1, places=5)  # 42 is only on the low E
        self.assertLess(float(said[1, 0]), 1e-6)                # fret 24 of it
        self.assertAlmostEqual(float(said[1].sum()), 1, places=5)


class Drawing(unittest.TestCase):
    def test_admission_alone_does_not_allow_validation_or_a_stale_artist_into_a_fold(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(data, "FOLDER", Path(folder)), \
                mock.patch.object(data.catalog, "demand") as demand, mock.patch.object(data.catalog, "lessons") as lessons:
            songs.save(Path(folder) / "songs.npz", some_clips(3, ["player"], np.random.default_rng(0)))
            for allowed in ([], [mock.Mock(id="song0", artist="another player")]):
                lessons.return_value = allowed
                with self.assertRaisesRegex(ValueError, "train ID and artist"):
                    data.load("songs", Path(folder))
            self.assertEqual(demand.call_count, 2)

    def test_pre_drawn_batches_never_include_zero_weight_rows(self):
        weight = np.array([0., .2, 0., .8])
        rows = model.draw(weight, 10, 512, seed=3)
        self.assertEqual(rows.shape, (10, 512))
        self.assertTrue(torch.equal(rows, model.draw(weight, 10, 512, seed=3)))
        self.assertTrue((weight[rows.numpy()] > 0).all())
        self.assertAlmostEqual(float((rows == 1).float().mean()), .2, delta=.03)

    def test_evenly(self):
        pitch, string = np.array([60] * 9 + [60] + [50]), np.array([3] * 9 + [2] + [1])
        weight = data.even(np.full(11, 1 / 11), pitch, string)
        self.assertAlmostEqual(weight[:9].sum(), weight[9])
        self.assertAlmostEqual(weight[10], 1 / 11)
        self.assertAlmostEqual(weight.sum(), 1)

    def test_never_from_the_artists_it_is_tested_on(self):
        rng, artists = np.random.default_rng(0), [f"artist {i}" for i in range(12)]
        with tempfile.TemporaryDirectory() as folder:
            for name in ("songs", "new", "guitarset"):
                songs.save(Path(folder) / f"{name}.npz", some_clips(60, artists, rng))
            mix = data.Mixture({"songs": 0.5, "new": 0.3, "guitarset": 0.2}, evenly=True, folder=Path(folder))
        for k in range(data.FOLDS):
            weight = mix.weights(k)
            for name in ("songs", "new"):
                of = np.array([data.fold(a) for a in mix.known[name]["artist"]])
                self.assertEqual(weight[mix.at[name]][of == k].sum(), 0)
                self.assertAlmostEqual(weight[mix.at[name]].sum(), mix.shares[name])
            self.assertTrue((weight[mix.heard_later(k)] == 0).all())
        self.assertIn(f"fold{data.fold('Tool')}", unseen("Tool").name)  # the same folds as the engine's other models


class Practice(unittest.TestCase):
    def test_keep_backing_artists_out_even_with_older_clips(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            items = [mock.Mock(id=f"song{i}", artist=f"artist {i}") for i in range(10)]
            songs.save(root / "songs.npz", some_clips(30, [s.artist for s in items], rng))
            log = root / "songs.txt"
            log.write_text("0 made: 3 clips of 12 notes, 2 at fret 10 or higher, -4 dB against song0.135, 9 s\n")
            for i, song in enumerate(items):
                rows = some_clips(3, [song.artist], rng)
                for row in rows:
                    del row["artist"]
                    row["song"] = i
                    if i:
                        row["back"] = song.id
                songs.save(root / f"band/songs/{i}.npz", rows)
            with mock.patch.object(data, "FOLDER", root), mock.patch.object(band, "FOLDER", root / "band"), \
                    mock.patch.object(band.catalog, "train_songs", return_value=items):
                with self.assertRaisesRegex(ValueError, "Missing train backing"):
                    band.pack()
                band.pack([0, 10], [log])
            mix = data.Mixture({"songs": 0.6, "band": 0.4}, evenly=True, folder=root)
        mix.notes = {}  # sampling must work independently of where the tensors live
        with self.assertRaises(ValueError):
            mix.weights(-1)
        for k in range(data.FOLDS):
            weight = mix.weights(k)[mix.at["band"]]
            folds = np.repeat([data.fold(s.artist) for s in items], 3)
            np.testing.assert_array_equal(weight > 0, folds != k)
            self.assertAlmostEqual(weight.sum(), 0.4)

    def test_notes_stand_where_they_say(self):
        rng = np.random.default_rng(1)
        sound, notes = band.play(band.Made(rng), np.array([0.0, 1.0, 1.0]), np.array([1, 1, 3]), np.array([3, 5, 5]), rng)
        self.assertEqual(notes[:, 2:].tolist(), [[48, 1, 3], [50, 1, 5], [60, 3, 5]])
        at, rise = clips.attack(sound.astype(float), notes[0, 0], 48)
        self.assertAlmostEqual(at, notes[0, 0], delta=0.03)
        self.assertLessEqual(notes[0, 1], notes[1, 0] + 0.02)  # a string stops when it is played again


class Runs(unittest.TestCase):
    def test_transcribed_neighbours_need_a_playable_match_to_teach(self):
        d = dict(opens=np.array(made.STANDARD), pitch=np.array([40, 50, 60, 67, 45]),
                 string=np.array([0, -1, 0, 5, 2]))
        np.testing.assert_array_equal(learnable(d), [True, False, False, True, False])

    def test_paired_comparisons(self):
        self.assertEqual(list(compare.interval({"a": [2, 2], "b": [2]})), [2, 2])
        with self.assertRaises(ValueError):
            compare.compare({"a": None}, {})

    def test_every_run_says_what_it_was_for(self):
        rows = train.read()
        self.assertEqual(len({r["run"] for r in rows}), len(rows))
        for r in rows:
            self.assertEqual(list(r), train.COLUMNS)
            self.assertTrue(r["why"] and r["shares"] and 0 < float(r["all"]) < 100, r["run"])



class Recorded(unittest.TestCase):
    """A made-up recording laid out as Guitar-TECHS is: a track for each string, and one named after the scale."""

    def setUp(self):
        import mido
        import soundfile as sf
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        at = Path(self.folder.name) / "techs/P1_scales"
        (at / "midi").mkdir(parents=True)
        self.played = [(1.0, "E", 45), (3.0, "e", 76), (5.0, "G", 60)]  # second, string, pitch
        rate, midi = band.RATE, mido.MidiFile(ticks_per_beat=1000)
        sound = np.random.default_rng(1).normal(0, 1e-4, 8 * rate).astype(np.float32)
        midi.tracks.append(mido.MidiTrack([mido.MetaMessage("track_name", name="F")]))
        for second, string, pitch in self.played:
            late = int((second + 0.05) * rate)  # heard a little after what the file says
            t = np.arange(rate) / rate
            sound[late:late + rate] += sum(np.sin(2 * np.pi * k * 440 * 2 ** ((pitch - 69) / 12) * t) / k for k in range(1, 6)) * np.exp(-3 * t) * 0.2
            track = mido.MidiTrack([mido.MetaMessage("track_name", name=string)])
            track += [mido.Message("note_on", note=pitch, velocity=90, time=int(second * 2000)), mido.Message("note_off", note=pitch, time=1600)]
            midi.tracks.append(track)
        midi.save(at / "midi/midi_F.mid")
        for how in ("directinput", "micamp"):
            (at / "audio" / how).mkdir(parents=True)
            sf.write(at / f"audio/{how}/{how}_F.wav", sound, rate)

    def test_the_track_says_the_string(self):
        with mock.patch.object(data, "FOLDER", Path(self.folder.name)):
            _, notes = band.techs_file("P1", "scales", "F")
        self.assertEqual([(string, fret, pitch) for _, string, fret, pitch, _ in notes], [(0, 5, 45), (5, 12, 76), (3, 5, 60)])
        for (at, *_, end), (second, *_) in zip(notes, self.played):
            self.assertAlmostEqual(at, second + 0.05, delta=0.04)  # a low note's window is long, so it seems to start a little early
            self.assertAlmostEqual(end, second + 0.8, delta=0.01)

    def test_a_practice_song_of_it(self):
        with mock.patch.object(data, "FOLDER", Path(self.folder.name)):
            sound, rows, _ = band.recorded("scales", np.random.default_rng(0))
        self.assertEqual(len(sound), band.SECONDS * band.RATE)
        self.assertGreater(len(rows), 20)  # played over and over
        self.assertTrue((rows[:, 2] == np.array(band.OPEN)[rows[:, 3].astype(int)] + rows[:, 4]).all())
        self.assertTrue((rows[:, 1] > rows[:, 0]).all())


if __name__ == "__main__":
    unittest.main()
