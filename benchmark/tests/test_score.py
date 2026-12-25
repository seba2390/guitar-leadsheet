import unittest
from dataclasses import replace

import numpy as np

from .. import catalog, tabs
from ..compare import compare

try:
    from .. import align, score
except ImportError:
    align = None

CHORDS = [("G", 7, (0, 4, 7)), ("E", 4, (0, 3, 7)), ("C", 0, (0, 4, 7)), ("D", 2, (0, 4, 7))]


def made(meter="4/4", beat=0.5, count=4):
    """A tab of 40 bars, a chord each, and the lead sheet that has all of it right, two seconds later."""
    bars, chords, notes, long = [], [], [], beat * count
    for i in range(40):
        name, root, steps = CHORDS[i % 4]
        a = i * long
        bars.append(tabs.Bar(a, a + long, meter, "G major", ""))
        chords.append((a, a + long, f"{name}:(1,{'b3' if steps[1] == 3 else '3'},5)"))
        notes += [tabs.Note(a + j * beat, a + (j + 1) * beat, 2, 0, 48 + root + steps[j % 3]) for j in range(count)]
    tab = tabs.Tab("", "", "", bars, [(0, 120)], chords, [], 0, [tabs.Track("Guitar", tabs.STANDARD, 0, notes)])
    t = np.array([0.0, tab.duration])
    fit = align.Fit(t, t + 2, 1.0, 1.0, 1.0, 0.0)
    result = {"beats": [n.start + 2 for n in notes], "downbeats": [b.start + 2 for b in bars], "bpm": 60 / beat,
              "meter_label": meter, "key": "G major", "shapes": [], "chords": [(a + 2, b + 2, x) for a, b, x in chords],
              "notes": [{"start": n.start + 2, "end": n.end + 2, "pitch": n.midi, "string": 2, "fret": 0} for n in notes],
              "open": tabs.STANDARD, "capo": 0}
    song = catalog.Song("a-b", "A", "B", "rock", None, meter, "G major", round(60 / beat), "standard", "no", "train", "file")
    return song, tab, fit, result


@unittest.skipIf(align is None, "needs librosa and mir_eval")
class Scores(unittest.TestCase):
    def test_a_right_lead_sheet_has_every_point(self):
        for kind in (("4/4", 0.5, 4), ("3/4", 0.5, 3), ("6/8", 0.8, 2)):
            song, tab, fit, result = made(*kind)
            got = score.score(song, tab, fit, 1.0, result)
            self.assertEqual(set(got), {"root", "majmin", "sevenths", "key", "key_near", "meter", "tempo", "tempo_level",
                                        "beat_f", "downbeat_f", "notes_p", "notes_r", "notes_f", "string", "fret",
                                        "tuning", "capo"})  # single notes: no voicings
            for k, v in got.items():
                self.assertAlmostEqual(v, 1.0, 3, f"{k} in {kind[0]}")

    def test_mistakes_cost_what_they_should(self):
        song, tab, fit, result = made()
        def got(**wrong):
            return score.score(song, tab, fit, 1.0, {**result, **wrong})
        minor = [(a, b, x.replace("(1,3", "(1,b3")) for a, b, x in result["chords"]]
        x = got(chords=minor)
        self.assertAlmostEqual(x["root"], 1.0, 3)
        self.assertAlmostEqual(x["majmin"], 0.25, 2)  # only the E minor bars
        x = got(bpm=240, key="E minor", meter_label="3/4")
        self.assertEqual((x["tempo"], x["tempo_level"], x["key"], x["key_near"], x["meter"]), (0, 1, 0, 0.3, 0))
        x = got(notes=result["notes"][::2], beats=[b + 0.25 for b in result["beats"]])
        self.assertEqual((x["notes_p"], x["notes_r"], x["beat_f"]), (1, 0.5, 0))
        self.assertAlmostEqual(got(notes=[{**n, "string": 3} for n in result["notes"]])["string"], 0)

    def test_a_guitar_that_is_not_in_standard_tuning(self):
        song, tab, fit, result = made()
        down = replace(tab, tracks=[replace(tab.tracks[0], tuning=tuple(p - 1 for p in tabs.STANDARD), capo=1)])
        got = score.score(song, down, fit, 1.0, result)
        self.assertEqual((got["tuning"], got["capo"], got["fret"]), (1, 0, 1))  # it sounds like standard
        self.assertNotIn("string", got)
        self.assertEqual(score.score(song, down, fit, 1.0, {**result, "open": (38, *tabs.STANDARD[1:]), "capo": 1})["tuning"], 0)

    def test_a_recording_that_starts_late_in_the_tab(self):
        song, tab, fit, result = made()
        early = align.Fit(fit.tab, fit.audio - 5, 1.0, 1.0, 1.0, 0.0)  # its first three seconds aren't there
        moved = [(max(a - 5, 0), b - 5, x) for a, b, x in result["chords"] if b > 5]
        self.assertAlmostEqual(score.score(song, tab, early, 0.1, {**result, "chords": moved})["majmin"], 1.0, 3)

    def test_voicings(self):
        song, tab, fit, result = made()
        shapes = {"G": (3, 2, 0, 0, 0, 3), "E": (0, 2, 2, 0, 0, 0), "C": (None, 3, 2, 0, 1, 0), "D": (None, None, 0, 2, 3, 2)}
        held = [[tabs.Note(a, b, k, f, tabs.STANDARD[k] + f) for k, f in enumerate(shapes[x[0]]) if f is not None]
                for a, b, x in tab.chords]
        strummed = replace(tab, tracks=[tabs.Track("Guitar", tabs.STANDARD, 0, sum(held, []))])
        right = [(a + 2, b + 2, list(shapes[x[0]])) for a, b, x in tab.chords]
        self.assertEqual(score.voicings(strummed, fit, {"open": tabs.STANDARD, "shapes": right}), {"voicing": 1, "voicing_notes": 1, "shape": 1})
        barre = [(a, b, [3, 5, 5, 4, 3, 3] if s[0] == 3 else s) for a, b, s in right]  # G as a barre chord
        x = score.voicings(strummed, fit, {"open": tabs.STANDARD, "shapes": barre})
        self.assertAlmostEqual(x["voicing"], 0.75)
        self.assertTrue(0.75 < x["voicing_notes"] < 1)
        self.assertEqual(score.voicings(tab, fit, {"shapes": right}), {})  # one note at a time is no voicing

    def test_what_is_not_sure_is_not_scored(self):
        song, tab, fit, result = made()
        x = score.score(replace(song, unscored="key"), tab, fit, 0.1, result)
        self.assertEqual(set(x), {"root", "majmin", "sevenths", "meter", "tempo", "tempo_level", "tuning", "capo"})
        x = score.score(replace(song, meter="mixed"), replace(tab, chords=[]), fit, 0.1, result)
        self.assertEqual(set(x), {"key", "key_near", "tempo", "tempo_level", "tuning", "capo"})


class Compare(unittest.TestCase):
    def test_a_loss_is_not_paid_for_by_a_gain(self):
        old = {"a": {"notes_f": 0.4, "string": 0.6}, "b": {"notes_f": 0.4}, "c": {"key": 1.0}}
        new = {"a": {"notes_f": 0.6, "string": 0.57}, "b": {"notes_f": 0.5}}
        rows = {r[0]: r for r in compare(old, new)}
        self.assertEqual(set(rows), {"notes_f", "string"})  # only songs and measures that both have
        self.assertEqual(rows["notes_f"][1], 2)
        self.assertFalse(rows["notes_f"][-1])
        self.assertTrue(rows["string"][-1])
        self.assertFalse(any(r[-1] for r in compare(old, new, allow=4)))


if __name__ == "__main__":
    unittest.main()
