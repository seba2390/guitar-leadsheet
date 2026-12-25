import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from .. import tabs

try:
    import librosa  # noqa: F401
    from .. import align
except ImportError:
    align = None


def song(seed, notes=160):
    """A tab of random half-second notes, two at a time."""
    rng = np.random.default_rng(seed)
    root = np.repeat(rng.integers(0, 12, notes // 8 + 1), 8)[:notes]
    pitch = 48 + root + rng.choice([0, 4, 7, 12, 16], notes)
    made = [tabs.Note(i / 2, i / 2 + 0.5, 0, 0, int(p)) for i, p in enumerate(pitch)]
    made += [tabs.Note(i / 2, i / 2 + 0.5, 1, 0, int(36 + root[i])) for i in range(notes)]
    bars = [tabs.Bar(i * 2.0, i * 2.0 + 2, "4/4", "C major", "") for i in range(notes // 4)]
    return tabs.Tab("", "", "", bars, [(0, 120)], [], [], 0, [tabs.Track("Guitar", tabs.STANDARD, 0, made)])


def play(tab, path, moved):
    """A plucked recording of the tab, each note at moved(its time)."""
    sr = 22050
    y = np.random.default_rng(0).normal(0, 0.002, int((moved(tab.duration) + 4) * sr))
    for n in tab.tracks[0].notes:
        a, z = int(moved(n.start) * sr), int(moved(n.end) * sr)
        t, f = np.arange(z - a) / sr, 440 * 2 ** ((n.midi - 69) / 12)
        y[a:z] += sum(np.sin(2 * np.pi * f * h * t) / h for h in (1, 2, 3)) * np.exp(-3 * t) * np.minimum(t * 200, 1)
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, sr, 0, "NONE", ""))
        w.writeframes((y / np.abs(y).max() * 32000).astype("<i2").tobytes())
    return path


@unittest.skipIf(align is None, "needs librosa")
class Align(unittest.TestCase):
    def test_finds_every_bar_and_tells_songs_apart(self):
        tab = song(1)
        def moved(t):  # starts late, plays slower than the tab, and drifts by a second
            return 3.0 + 1.04 * t + np.sin(t / 12)
        with tempfile.TemporaryDirectory() as d:
            audio = play(tab, Path(d) / "a.wav", moved)
            fit, wrong = align.align(tab, audio), align.align(song(2), audio)
            fine, tight = align.refine(tab, audio, fit)
            sound = align._attacks(audio)[1]
        starts = np.array([b.start for b in tab.bars])
        off = np.abs(fit(starts) - moved(starts))
        self.assertLess(np.median(off), 0.06)
        self.assertLess(np.percentile(off, 95), 0.15)
        off = np.abs(fine(starts) - moved(starts))
        self.assertLess(np.median(off), 0.03)
        self.assertLess(np.percentile(off, 95), 0.08)
        late = align.Fit(fine.tab, fine.audio + 0.1, 1, 1, 1, 0)
        self.assertGreater(tight, 0.4)
        self.assertLess(align.tightness(tab, sound, late), 0.2)
        self.assertTrue(fit.sure)
        self.assertFalse(wrong.sure)


if __name__ == "__main__":
    unittest.main()
