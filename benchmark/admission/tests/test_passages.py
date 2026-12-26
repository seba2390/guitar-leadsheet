"""The passages where one guitar of several plays alone: finding them, every rule broken once, and that nothing else gets out."""
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from ... import align, catalog, run, score, tabs
from .. import isolated, limits, match, parts, passages, passes, second
from .test_admission import a_song, a_tab, note, track

GOOD = {"strings": 6, "unplayable": 0, "seconds": 20, "notes": 120, "different": 9, "level": -8, "jump": 0.1, "heard": 0.8, "sure": 9, "in_time": 1,
        "pitch": 0.4, "elsewhere": 0.3, "lag": 0.01, "other": 0.1, "crowd": 1.1, "width": 0.1}
WHOLE = {"other_version": 0, "length": 1, "pitch": 0.1, "jump": 0.2}
LINE = [0, 2, 4, 5, 7, 9, 11]


def melody(a, b, low=45, step=0.25, seed=1):
    rng = np.random.default_rng(seed)
    at = np.arange(a, b, step)
    return [tabs.Note(float(t), float(t + step), 1, 0, low + 12 * (k // 7) + LINE[k % 7]) for t, k in zip(at, rng.integers(0, 14, len(at)))]


def two_guitars():
    """Alone until 20, together until 40, the second alone until 60. Bars of two seconds."""
    return a_tab(track("Lead", melody(0, 40)), track("Rhythm", melody(20, 60, seed=2)), track("Bass", [note(t, 33) for t in range(60)], 33, (28, 33, 38, 43)), bars=30)


def guide(*of, bars=30):
    return {"total_bars": bars, "guitars": [{"track_number": n, "isolated_passages": [{"start_bar": a, "end_bar": b} for a, b in p]} for n, p in of]}


def row(sid="a-song", track=1, start=0.0, end=20.0, **more):
    return {"id": sid, "track": track, "first": 1, "last": 10, "start": start, "end": end, "tab": "t", "audio": "a", "guide": "g",
            "measured_by": parts.measured_by(), **{f"song_{k}": v for k, v in WHOLE.items()}, **GOOD, **more}


def sound(*tracks, seconds=62, late=0.0, up=0, pan=None):
    """What a separated guitar of plain tones gives."""
    fps = align.SR / 512
    q = np.full((72, int(seconds * fps)), 0.004)
    at = np.zeros((72, q.shape[1] // second.EVERY + 1))
    for t, side in zip(tracks, pan or [0] * len(tracks)):
        for n in t.notes:
            i, j = int((n.start + late) * fps), int((n.end + late - 0.03) * fps)
            q[n.midi + up - match.LOW, i:j] = np.linspace(1, 0.6, j - i)
            at[n.midi + up - match.LOW, i // second.EVERY:j // second.EVERY + 1] = side
    x = np.arange(0, seconds, 0.1)
    fit = align.Fit(x, x, 1.0, 1.0, 0.1, 0.0)
    return passages.Heard(np.full(seconds * 10, 0.1), np.full(seconds * 10, 0.08), q, at, fps, fit, fit, 0.7)


class Finding(unittest.TestCase):
    def test_a_pitch_window_cannot_bridge_two_admitted_passages(self):
        tab = replace(two_guitars(), spans=[(0., 5.), (5.2, 10.)])
        ok = run.taught(tab, lambda t: t, [3., 4.5, 6.], duration=1)
        self.assertEqual(ok.tolist(), [True, False, True])

    def test_only_where_no_other_guitar_sounds_or_rings(self):
        got = passages.find(two_guitars(), guide((1, [(1, 10)]), (2, [(21, 30)])))
        self.assertEqual([(p.track, p.first) for p in got], [(1, 1), (2, 21)])
        self.assertAlmostEqual(got[0].end, 20 - passages.EARLY)
        self.assertAlmostEqual(got[1].start, 40 + passages.RING)

    def test_an_annotation_can_only_take_away(self):
        tab = two_guitars()
        self.assertEqual(passages.find(tab, guide((1, []), (2, []))), [])
        wide = passages.find(tab, guide((1, [(1, 30)]), (2, [(1, 30)])))   # it names bars where both play
        self.assertEqual([round(p.end - p.start) for p in wide], [20, 19])
        self.assertEqual(passages.find(tab, guide((1, [(1, 10)]), bars=29)), [])  # it is about another tab
        self.assertEqual(passages.find(tab, guide((1, [(9, 3), (28, 99)]))), [])   # bars that don't exist

    def test_a_long_note_of_the_other_guitar_keeps_a_passage_out(self):
        tab = two_guitars()
        tab.tracks[1].notes.insert(0, tabs.Note(2.0, 14.0, 0, 0, 40))  # one attack, twelve seconds of sound
        got = passages.find(tab, guide((1, [(1, 10)])))
        self.assertTrue(all(p.end <= 2 or p.start >= 14 + passages.RING for p in got))

    def test_what_counts_as_another_guitar(self):
        for name, program, is_one in (("Banjo", 105, True), ("Mandolin", None, True), ("12-string", 25, True), ("Flute", 73, False), ("Vocals", 25, False),
                                      ("Bass", 33, False), ("Piano", 0, False)):
            tab = a_tab(track("Guitar"), track(name, program=program, tuning=(55, 62, 69, 76)))
            self.assertEqual(len(passages.rivals(tab)), 1 + is_one, name)


class Rules(unittest.TestCase):
    def test_each_rule_can_fail_a_passage(self):
        self.assertEqual(parts.why_not(row()), [])
        self.assertEqual(set(GOOD), {r.name for r in limits.PASSAGE})
        bad = {"strings": 7, "unplayable": 0.1, "seconds": 3, "notes": 7, "different": 2, "level": -30, "jump": 3, "heard": 0.4, "sure": 1, "in_time": 0.5,
               "pitch": 0, "elsewhere": -0.1, "lag": 0.15, "other": 0.5, "crowd": 3, "width": 0.6}
        for name, v in bad.items():
            for wrong in (v, "", "nan"):
                self.assertEqual(len(parts.why_not(row(**{name: wrong}))), 1, name)
        for name, v in {"other_version": 1, "length": 9, "pitch": -0.1, "jump": 5}.items():
            self.assertEqual(len(parts.why_not(row(**{f"song_{name}": v}))), 1, name)
        for name in ("tab", "audio", "guide"):
            self.assertEqual(len(parts.why_not(row(**{name: ""}))), 1, name)
        self.assertEqual(len(parts.why_not(row(measured_by="before"))), 1)

    def test_every_passage_that_passes_counts_however_few_notes_the_guitar_has(self):
        got = parts.parts([row(notes=8), row(notes=39, start=30.0, end=50.0), row(notes=90, track=2), row(notes=7, track=3)])
        self.assertEqual({k: p.spans for k, p in got.items()}, {"a-song~1": ((0, 20), (30, 50)), "a-song~2": ((0, 20),)})

    def test_broken_on_purpose(self):
        tab = two_guitars()
        p = passages.find(tab, guide((1, [(1, 10)])))[0]
        fails = lambda heard, **k: {n.name for n in limits.PASSAGE if n.broken(passages.measure(tab, heard, p, **k))}
        lead = tab.tracks[0]
        self.assertEqual(fails(sound(lead)), set())
        self.assertIn("pitch", fails(sound(lead, up=1)))
        self.assertIn("lag", fails(sound(lead, late=0.15)))
        self.assertIn("heard", fails(sound(track(notes=melody(0, 60, seed=9)))))
        hidden = track(notes=[replace(n, midi=n.midi + 13) for n in melody(0, 60, seed=5)])   # a guitar the tab doesn't have
        self.assertTrue({"other", "width"} <= fails(sound(lead, hidden, pan=[-0.8, 0.8])))


class TheGate(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.data = Path(d.name)
        (self.data / "parts").mkdir()
        (self.data / "parts" / "a-song.gp").write_text("tab")
        (self.data / "parts" / "a-song.m4a").write_text("audio")
        self.guide = self.data / "parts" / "a-song.guitars.json"
        self.guide.write_text("annotation")
        self.rows = [row(tab=passes.fingerprint(self.data / "parts" / "a-song.gp"), audio=passes.fingerprint(self.data / "parts" / "a-song.m4a"),
                         guide=passes.fingerprint(self.guide))]
        for target, name, value in ((catalog, "DATA", self.data), (parts, "load", lambda *_: self.rows)):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)

    def test_a_part_gives_only_what_was_admitted(self):
        with mock.patch.object(tabs, "read", return_value=two_guitars()):
            tab = catalog.read_tab("a-song~1")
        self.assertEqual([t.name for t in tab.tracks], ["Guitar", "Bass"])
        self.assertIs(tabs.main_guitar(tab), tab.tracks[0])
        self.assertTrue(all(0.1 <= n.start < 19.9 for t in tab.tracks for n in t.notes))
        ok = run.taught(tab, lambda t: t + 3.0, [3.1, 4.0, 22.7, 22.9, 40.0])
        self.assertEqual(ok.tolist(), [False, True, True, False, False])
        with mock.patch.object(tabs, "read", return_value=two_guitars()):
            self.rows[0]["track"] = 2
            self.assertIsNone(tabs.main_guitar(catalog.read_tab("a-song~2")))  # it doesn't play there

    def test_nothing_else_gets_out(self):
        self.assertRaises(passes.NotAdmitted, catalog.tab_of, "a-song~1")   # the whole tab
        self.assertRaises(passes.NotAdmitted, catalog.read_tab, "a-song~2")  # another guitar
        with mock.patch.object(passes, "load", return_value={}):
            self.assertRaises(passes.NotAdmitted, passes.demand, ["a-song"], "a test")
        (self.data / "parts" / "a-song.gp").write_text("changed")
        self.assertRaises(passes.NotAdmitted, catalog.read_tab, "a-song~1")
        self.rows[0]["other"] = 0.9
        self.assertRaises(passes.NotAdmitted, parts.demand, ["a-song~1"], "a test")

    def test_changed_or_missing_annotation_invalidates_the_part(self):
        self.guide.write_text("different")
        self.assertRaises(passes.NotAdmitted, catalog.read_tab, "a-song~1")
        self.guide.unlink()
        self.assertRaises(passes.NotAdmitted, catalog.read_tab, "a-song~1")

    def test_a_sustain_ends_at_the_edge_of_the_passage(self):
        tab = two_guitars()
        tab.tracks[0].notes = [replace(note(18, 60), end=22)]
        self.assertEqual(tabs.only(tab, 1, [(0, 20)]).tracks[0].notes[0].end, 20)
        self.assertEqual(tab.tracks[0].notes[0].end, 22)

    def test_training_can_reserve_all_validation_and_test_artists(self):
        songs = [a_song(), a_song("b", artist="The Band", split="validation"), a_song("c", artist="C", split="test")]
        extra = [a_song("x~1", artist="Band"), a_song("y~1", artist="C"), a_song("z~1", artist="D")]
        with mock.patch.object(catalog, "load", return_value=songs), mock.patch.object(catalog, "supplement", return_value=extra), \
                mock.patch.dict(os.environ, LEADSHEET_SUPPLEMENT="train-artists"):
            self.assertEqual(catalog.lessons(), [songs[0], extra[2]])

    def test_no_other_version_of_a_benchmark_song_teaches(self):
        song, held = a_song(artist="The Band", title="One"), isolated.held_back
        for split in ("train", "validation", "test"):
            self.assertIsNone(held(replace(song, split=split), []))  # what it was drawn for before it failed
            self.assertIsNone(held(song, [a_song("b", artist="Band", title="Two", split=split)]))
            self.assertTrue(held(song, [a_song("b", artist="Band", title="One (Live)", split=split)]))
        for split in ("validation", "test"):
            self.assertTrue(held(song, [a_song("b", artist="Others", title="One (Cover)", split=split)]))

    def test_an_artist_who_taught_is_scored_by_models_that_never_heard_them(self):
        part, song = a_song("x~1", artist="The Band"), lambda split: a_song("b", artist="Band", title="Two", split=split)
        every = dict.fromkeys(run.unseen("anyone"), ["b-other"])
        with mock.patch.object(catalog, "supplement", return_value=[part]), \
                mock.patch.object(catalog, "learned", return_value={**every, "note_model": ["x~1"]}):
            for split in ("validation", "test"):
                self.assertEqual(run.models(song(split)), {"note_model": run.unseen("The Band")["note_model"]})
                self.assertEqual(run.models(replace(song(split), artist="Others")), {})

    def test_models_are_not_taught_by_anything_else(self):
        with mock.patch.object(catalog, "SUPPLEMENT", self.data / "supplement.csv"):
            catalog.save([a_song()], catalog.SUPPLEMENT)
            with mock.patch.object(catalog, "listed", side_effect=lambda path=None: [a_song()] if path else []):
                self.assertEqual([s.id for s in catalog.supplement()], ["a-song~1"])
                self.rows[0]["width"] = 0.9
                self.assertEqual(catalog.supplement(), [])
            with mock.patch.object(catalog, "listed", side_effect=lambda path=None: [a_song()] if path else [a_song("x", split="test")]):
                self.rows[0]["width"] = 0.1
                self.assertRaises(passes.NotAdmitted, catalog.supplement)


if __name__ == "__main__":
    unittest.main()
