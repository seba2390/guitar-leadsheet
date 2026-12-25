"""madnet gives madmom's own answers."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import madmom  # noqa: F401
    import soundfile as sf

    from leadsheet.sound import madnet
except ImportError:
    madnet = None

SR = 44100


def chords_and_drums(seconds):
    """Something for the networks to hear: a chord a second, with a click every half."""
    rng, t = np.random.default_rng(0), np.arange(SR) / SR
    bars = []
    for i in range(seconds):
        root = 110 * 2 ** ([0, 5, 7, 3][i % 4] / 12)
        x = sum(np.sin(2 * np.pi * root * k * t) for k in (1, 1.26, 1.5, 2, 4)) * np.exp(-2 * t) / 8
        for at in (0, SR // 2):
            x[at:at + 2000] += rng.normal(size=2000) * np.exp(-np.arange(2000) / 300) / 3
        bars.append(x)
    return np.concatenate(bars)


@unittest.skipIf(madnet is None, "needs madmom, numba and soundfile")
class SameAsMadmom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.wav = Path(cls.dir.name) / "song.wav"
        y = chords_and_drums(5)[:-3000]
        sf.write(cls.wav, np.stack([y, y * 0.5], 1), SR)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def same(self, ours, theirs, within):
        theirs = np.asarray(theirs)
        self.assertEqual(ours.shape, theirs.shape)
        self.assertGreater(np.ptp(theirs), 0.01)
        self.assertLess(np.abs(ours - theirs).max(), within)

    def test_beats(self):
        from madmom.features.downbeats import RNNDownBeatProcessor
        self.same(madnet.downbeats(self.wav), RNNDownBeatProcessor()(str(self.wav)), 1e-3)

    def test_chords(self):
        from madmom.features.chords import CNNChordFeatureProcessor
        self.same(madnet.chord_features(self.wav, "cpu"), CNNChordFeatureProcessor()(str(self.wav)), 1e-3)

    def test_key(self):
        from madmom.features.key import CNNKeyRecognitionProcessor
        self.same(madnet.key_probabilities(self.wav, "cpu"), CNNKeyRecognitionProcessor()(str(self.wav))[0], 1e-3)

    def test_deep_chroma(self):
        from madmom.audio.chroma import DeepChromaProcessor
        self.same(madnet.deep_chroma(self.wav), DeepChromaProcessor()(str(self.wav)), 1e-4)

    def test_exp(self):
        x = np.linspace(-80, 80, 1001, dtype=np.float32)
        y, whole = np.empty_like(x), np.empty(len(x), np.int32)
        madnet._exp(x, y, whole, whole.view(np.float32))
        self.assertLess(np.abs(y / np.exp(x.astype(float)) - 1).max(), 3e-7)


if __name__ == "__main__":
    unittest.main()
