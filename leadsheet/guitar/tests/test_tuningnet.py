import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf
import torch

from leadsheet.guitar import overtones, tuningfinder, tuningnet
from leadsheet.guitar.tuning import STANDARD, Guitar


def song(opens=STANDARD, seconds=12):
    """A guitar that plucks its open strings one after another, and nobody else: (notes, sound)"""
    time, sound, notes = np.arange(seconds * overtones.RATE) / overtones.RATE, 0, []
    for n in range(4 * (seconds - 1)):
        at, pitch = n / 4, opens[n % 6]
        t = time - at
        for k in (1, 2, 3):
            sound = sound + (t > 0) * np.exp(-3 * t.clip(0)) * np.sin(2 * np.pi * overtones.hertz(pitch) * k * t) / k
        notes.append({"start": at, "end": at + .5, "pitch": pitch, "conf": .9})
    return notes, (.1 * sound).astype(np.float32)


def bundle(folder, judge=0.):
    torch.manual_seed(0)
    one = dict(low=tuningnet.LowNet().state_dict(), ear=tuningnet.Ear(told=False).state_dict(), judge=tuningnet.Judge(48, 1).state_dict(),
               usual=torch.zeros(6, tuningnet.FRETS))
    counts = dict(judge=torch.tensor(judge), usual=torch.tensor(0.), **{k: torch.zeros(n) for k, n in tuningnet.CLUES.items()})
    torch.save(dict(size=[48, 1], listeners=[one, one], counts=counts), folder / "net.pt")
    return folder / "net.pt"


class Finding(unittest.TestCase):
    def find(self, judge=0., **asked):
        notes, sound = song()
        low = np.zeros(12 * tuningnet.LOW_RATE, np.float32)
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / "alone.wav"
            sf.write(wav, sound, overtones.RATE)
            low[:] = sound[::overtones.RATE // tuningnet.LOW_RATE][:len(low)]
            return tuningnet.find(notes, (low, 0 * low + 1e-4, 1.), wav, wav, bundle(Path(folder), judge), device="cpu", **asked)

    def test_with_nothing_heard_it_says_what_the_finder_says(self):
        self.assertEqual(self.find().open, STANDARD)

    def test_what_the_player_said_holds(self):
        found = self.find(judge=1., capo=2)
        self.assertEqual(found.capo, 2)
        self.assertEqual(self.find(judge=1., tuned=STANDARD).tuned, STANDARD)

    def test_a_guitar_by_itself_is_left_to_the_finder(self):
        with mock.patch.object(tuningfinder, "find", return_value=Guitar()) as finder:
            tuningnet.find([], None, None, "no such file")
        finder.assert_called_once()

    def test_profile_bundle_leaves_a_partial_setting_to_the_finder(self):
        notes, _ = song()
        low = np.zeros(tuningfinder.WINDOW + 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "profiles.pt"
            torch.save({"resonance": torch.zeros(48)}, path)
            with mock.patch.object(tuningfinder, "find", return_value=Guitar()) as finder:
                tuningnet.find(notes, (low, low, 1.), "alone", "guitar", path, capo=2)
            finder.assert_called_once_with(notes, (low, low, 1.), None, None, 2)

    def test_every_way_has_a_guitar(self):
        for k in (0, tuningnet.KNOWN - 1, tuningnet.KNOWN, len(tuningnet.WAYS) - 1):
            self.assertEqual(tuningnet.guitar(k).open, tuple(tuningnet.WAYS[k]))
            self.assertGreaterEqual(tuningnet.guitar(k).capo, 0)


if __name__ == "__main__":
    unittest.main()
