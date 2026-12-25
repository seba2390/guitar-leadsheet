import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from ...device import best_device
from .. import overtones, reader, stringnet
from ..tuning import Guitar


class Hearing(unittest.TestCase):
    def test_picture_cache_depends_on_sound_and_ordered_notes(self):
        sound = np.zeros(44100, np.float32)
        start, end, pitch = np.array([.2, .4]), np.array([.4, .6]), np.array([50, 55])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "pictures.npz"
            with mock.patch.object(stringnet, "_pictures", wraps=stringnet._pictures) as make:
                first = stringnet.pictures(sound, start, end, pitch, path)
                again = stringnet.pictures(sound, start, end, pitch, path)
                self.assertEqual(make.call_count, 1)
                self.assertEqual(first.keys(), again.keys())
                for k, v in first.items():
                    np.testing.assert_array_equal(v, again[k])
                for a in (sound, start, end, pitch):
                    a[0] += 1 if a is pitch else .01
                    stringnet.pictures(sound, start, end, pitch, path)
                self.assertEqual(make.call_count, 5)

    def test_sounding_pitch_and_capo_in_time_order(self):
        # The hand model sees pitches shifted down by two. The ear needs the recording's pitches.
        notes = [dict(pitch=p, start=t, end=t + .25) for t, p in ((.6, 62), (.3, 42), (1., 95))]
        base = np.zeros((3, 6))
        held = Guitar((42, 47, 52, 57, 61, 66), 2)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "guitar.wav"
            sf.write(path, np.zeros((44100, 2)), 44100)
            with mock.patch.object(stringnet, "load"), mock.patch.object(stringnet, "costs") as costs:
                costs.return_value = np.repeat([[1.], [2.]], 6, axis=1)
                result = stringnet.listen(notes, base, held, path, "weights")
        d = costs.call_args.args[0]
        self.assertEqual(d["pitch"].tolist(), [42, 62])
        self.assertEqual(stringnet.inputs(d)["fret"][0, 0].item(), 0)
        self.assertEqual(result[:, 0].tolist(), [2., 1., 0.])
        self.assertFalse(base.any())

    def test_extra_evidence_is_relative_and_only_on_playable_strings(self):
        d = dict(pitch=np.array([50]), opens=np.array(Guitar().open))
        a = np.array([[1., 2., 3., 40., 50., 60.]])
        plain = np.array([[0., 0., 0., 0., 0., 0.]])
        np.testing.assert_allclose(stringnet.evidence(d, a, a + 1), 0)
        delta = stringnet.evidence(d, a, plain)
        self.assertGreater(delta[0, 2], 0)
        self.assertLess(delta[0, 0], 0)
        self.assertFalse(delta[0, 3:].any())

    def test_bundle_runs_without_training_code(self):
        torch.manual_seed(0)
        nets = [stringnet.StringNet(sound=s).eval() for s in (False, True)]
        weigher = stringnet.Weigher(13, 8)
        d = stringnet.pictures(np.zeros(44100), np.array([.3]), np.array([.5]), np.array([42]))
        d.update(pitch=np.array([42]), start=np.array([.3]), opens=np.array(Guitar().open), engine=np.zeros((1, 6)))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bundle.pt"
            torch.save(dict(listeners=[[net.half().state_dict()] for net in nets], weighers=[weigher.state_dict()],
                            usual=torch.zeros(2, 6, 16)), path)
            costs = stringnet.costs(d, stringnet.load(path), .7)
        self.assertEqual(costs.shape, (1, 6))
        self.assertTrue(np.isfinite(costs).all())
        self.assertEqual(costs.argmin(1).item(), 0)
        self.assertGreater(costs[0, 1], 10)

    def test_notes_together_are_what_each_is_by_itself(self):
        rng = np.random.default_rng(0)
        time = np.arange(3 * overtones.RATE) / overtones.RATE
        sound = sum(np.sin(2 * np.pi * overtones.hertz(p) * k * time) / k * (time > at) for p, at in ((40, .5), (52, 1), (59, 2)) for k in (1, 2, 3))
        sound = (sound + rng.normal(0, .01, len(time))).astype(np.float32)
        start, pitch = np.array([-.05, .5, 1, 1, 2, 2.95]), np.array([88, 40, 52, 40, 59, 36])
        when, rise = overtones.attacks(sound, start, pitch)
        made = overtones.clips(sound, when, pitch)
        for i, p in enumerate(pitch):
            self.assertEqual((when[i], rise[i]), overtones.attack(sound, start[i], p))
            picture, envelope, told = overtones.clip(sound, when[i], p)
            np.testing.assert_array_equal(made["picture"][i], picture)
            np.testing.assert_array_equal(made["envelope"][i], envelope)
            self.assertAlmostEqual(made["share"][i], told["share"])
            self.assertAlmostEqual(overtones.clear(made["strong"][i], p, [45]), overtones.clearness(sound, when[i], p, [45]))
        self.assertLess(abs(when[1] - .5), .06)
        whole = np.abs(np.fft.rfft(np.r_[np.zeros(0), sound[int(1.5 * 44100) - 2048:int(1.5 * 44100) + 2048]] * np.hanning(4096), overtones.PADDED))
        np.testing.assert_allclose(overtones.spectra(sound, [1.5], 4096)[0], whole / np.hanning(4096).sum() * 2, atol=1e-12)

    def test_the_graphics_card_says_the_same(self):
        torch.manual_seed(0)
        pitch, start = np.array([42, 45, 50]), np.array([.2, .4, .6])
        d = stringnet.pictures(np.random.default_rng(0).normal(0, .1, 44100), start, start + .2, pitch)
        d.update(pitch=pitch, start=start, opens=np.array(Guitar().open), engine=np.zeros((3, 6)), conf=np.ones(3))
        net = reader.Reader(3, 6, wide=64, layers=1).eval()
        trained = [[stringnet.StringNet(sound=s).eval()] for s in (False, True)], [], np.zeros((2, 6, 16)), [net]
        np.testing.assert_allclose(stringnet.costs(d, trained, .5, where=best_device()), stringnet.costs(d, trained, .5), atol=.05)

    def test_a_bundle_can_read_the_song_instead_of_weighing(self):
        torch.manual_seed(0)
        nets, net = [stringnet.StringNet(sound=s).eval() for s in (False, True)], reader.Reader(3, 6, wide=64, layers=1)
        pitch, start = np.array([42, 45, 50]), np.array([.2, .4, .6])
        d = stringnet.pictures(np.zeros(44100), start, start + .2, pitch)
        d.update(pitch=pitch, start=start, opens=np.array(Guitar().open), engine=np.zeros((3, 6)), conf=np.ones(3))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bundle.pt"
            torch.save(dict(listeners=[[n.state_dict()] for n in nets], readers=[dict(size=net.size, state=net.half().state_dict())],
                            usual=torch.zeros(2, 6, 16)), path)
            costs = stringnet.costs(d, stringnet.load(path), 1.)
        self.assertEqual(costs.shape, (3, 6))
        self.assertEqual(costs[0].argmin(), 0)
        self.assertGreater(costs[1, 2], 10)
