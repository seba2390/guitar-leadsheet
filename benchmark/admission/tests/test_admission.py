"""Every rule on a good example and on one broken on purpose, and that no song gets past the checklist."""
import re
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

from ... import align, catalog, intake, recordings, tabs
from .. import check, collection, limits, match, passes, recording, tab as of_tab

GOOD = {"guitars": 1, "bars": 0.9, "strings": 6, "notes": 800, "unplayable": 0.0, "other_version": 0, "level": -8.0,
        "length": 2.0, "pitch": 0.08, "jump": 0.5, "in_time": 1.0, "heard": 0.75}
REPO = Path(__file__).resolve().parents[3]


def note(start, midi, string=0, fret=3):
    return tabs.Note(start, start + 0.4, string, fret, midi)


def track(name="Guitar", notes=None, program=25, tuning=(40, 45, 50, 55, 59, 64), capo=0):
    return tabs.Track(name, tuning, capo, [note(i / 2, 43 + i % 5, i % 6) for i in range(240)] if notes is None else notes, program)


def a_tab(*tracks, bars=60):
    return tabs.Tab("T", "A", "", [tabs.Bar(2.0 * i, 2.0 * i + 2, "4/4", "C major", "") for i in range(bars)], [(0, 120)], [], [], 0,
                    list(tracks) or [track()])


def a_song(sid="a-song", artist="A", title="Song", split="train"):
    return catalog.Song(sid, artist, title, "rock", 1990, "4/4", "C major", 120, "standard", "no", split, "file")


def row(sid="a-song", **more):
    return {"id": sid, "tab": f"tab of {sid}", "audio": f"audio of {sid}", "measured_by": passes.measured_by(), **GOOD, **more}


class Limits(unittest.TestCase):
    def test_a_good_song_passes_and_each_rule_can_fail_it(self):
        self.assertEqual(limits.broken(GOOD), [])
        self.assertEqual(set(GOOD), set(limits.NUMBERS))
        bad = {"guitars": 2, "bars": 0.29, "strings": 7, "notes": 99, "unplayable": 0.1, "other_version": 1, "level": -30, "length": 7.5,
               "pitch": -0.01, "jump": 5, "in_time": 0.5, "heard": 0.3}
        for name in limits.NUMBERS:
            self.assertEqual(len(limits.broken({**GOOD, name: bad[name]})), 1, name)
            self.assertEqual(len(limits.broken({**GOOD, name: ""})), 1, f"{name} missing")
            self.assertEqual(len(limits.broken({**GOOD, name: "nan"})), 1, f"{name} not a number")
        self.assertEqual(len(limits.broken({**GOOD, "length": -7.5})), 1)


class TheTab(unittest.TestCase):
    def test_guitars(self):
        count = lambda *t: len(of_tab.guitars(a_tab(*t)))
        bass, voice = track("Bass", program=33, tuning=(28, 33, 38, 43)), track("Vocals", program=25)
        self.assertEqual(count(track(), bass, voice, track("@$Chords$@"), track("Drums", tuning=(0,) * 6), track("Piano", program=0)), 1)
        self.assertEqual(count(track("Lead"), track("Rhythm")), 2)
        self.assertEqual(count(track(), track("Guitar 2", program=52)), 2)  # called a guitar, whatever its sound
        self.assertEqual(count(track(), track("Guitar 2", notes=[])), 1)    # it never plays
        self.assertEqual(count(track("Lead vocals", program=52)), 0)

    def test_what_a_hand_can_play(self):
        hand = lambda *n, **more: of_tab.unplayable(a_tab(track(notes=list(n), **more)))
        self.assertEqual(hand(note(0, 43, 0, 3), note(0, 48, 1, 3)), 0)
        self.assertEqual(hand(note(0, 41, 0, 1), note(0, 57, 1, 12)), 1)         # eleven frets apart
        self.assertEqual(hand(note(0, 40, 0, 0), note(0, 57, 1, 12)), 0)         # an open string needs no finger
        self.assertEqual(hand(note(0, 43, 0, 3), note(0, 45, 0, 5)), 1)          # one string, two notes
        self.assertEqual(hand(note(0, 66, 0, 23), note(1, 43, 0, 3), capo=3), 0.5)  # past the last fret

    def test_the_numbers(self):
        got = of_tab.measure(a_tab())
        self.assertEqual((got["guitars"], got["bars"], got["strings"], got["notes"], got["unplayable"]), (1, 1.0, 6, 240, 0))
        self.assertEqual(of_tab.measure(a_tab(track("Piano", program=0)))["guitars"], 0)


class TheRecording(unittest.TestCase):
    def test_other_versions(self):
        words = lambda title, of="Song": recording.other_version({"title": title}, a_song(title=of))
        for title in ("Song (Live at Wembley)", "Song - Cover", "Song (sped up)", "Song [Karaoke]", "Song nightcore", "Song (Remix)"):
            self.assertTrue(words(title), title)
        for title in ("Song (Official Audio)", "Song (2011 Remaster)", "Song"):
            self.assertEqual(words(title), [], title)
        self.assertEqual(words("Live Forever", of="Live Forever"), [])

    def test_silence_and_loudness(self):
        levels = np.r_[np.zeros(20), np.full(100, 0.1), np.zeros(30)]
        self.assertEqual(recording.sounding(levels), (2.0, 12.0))
        self.assertEqual(recording.sounding(np.zeros(5)), (0.0, 0.0))
        self.assertAlmostEqual(recording.guitar_level(levels, levels / 10, levels > 0), -20, 3)
        self.assertEqual(recording.guitar_level(levels, levels, levels > 1), -99)


class TabAndRecording(unittest.TestCase):
    """A song made of plain tones, so that what is right is known."""
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        midi = np.cumsum(rng.choice([-2, -1, 1, 2, 3, -3], 240)) % 24
        steps = [0, 2, 4, 5, 7, 9, 11]
        cls.notes = [note(i / 4, 45 + 12 * (int(m) // 7) + steps[int(m) % 7]) for i, m in enumerate(midi)]
        cls.tab = a_tab(track(notes=cls.notes), bars=30)
        fps = align.SR / 512
        cls.fps, cls.spectrum = fps, np.full((72, int(62 * fps)), 0.01)
        for n in cls.notes:
            cls.spectrum[n.midi - match.LOW, int(n.start * fps):int((n.start + 0.25) * fps)] = 1
        cls.straight = align.Fit(np.arange(0, 61, 0.1), np.arange(0, 61, 0.1), 1.0, 1.0, 0.1, 0.0)

    def test_length(self):
        self.assertAlmostEqual(match.length(self.tab, (0.5, 63.5)), 3)
        self.assertAlmostEqual(match.length(self.tab, (0.0, 50.0)), -10)

    def test_notes_are_heard_where_they_are_and_nowhere_else(self):
        right = match.notes_heard(self.notes, self.spectrum, self.fps, self.straight)
        self.assertGreater(right.mean(), 0.95)
        self.assertEqual(match.in_time(self.notes, right), 1)
        wrong = match.notes_heard([replace(n, midi=n.midi + 1) for n in self.notes], self.spectrum, self.fps, self.straight)
        self.assertLess(wrong.mean(), limits.RULES[-1].low)
        half = right & (np.arange(len(right)) < len(right) // 2)
        self.assertEqual(match.in_time(self.notes, half), 0.5)

    def test_a_missing_part_makes_the_tab_leap(self):
        self.assertLess(match.jump(self.tab, self.straight), 0.01)
        slower = align.Fit(self.straight.tab, self.straight.tab * 1.03 + 2, 1.03, 1, 0.1, 0)
        self.assertLess(match.jump(self.tab, slower), 0.01)
        x = self.straight.tab
        lacking = align.Fit(x, x + np.where(x > 30, 8.0, 0.0), 1.0, 1, 0.1, 0)
        self.assertAlmostEqual(match.jump(self.tab, lacking), 8, 1)

    def test_the_pitch(self):
        heard = align.tab_features(self.tab)
        self.assertGreater(align.align(self.tab, None, heard=heard).lead, 0)
        higher = a_tab(track(notes=[replace(n, midi=n.midi + 1) for n in self.notes]), bars=30)
        self.assertLess(align.align(higher, None, heard=heard).lead, 0)


class Together(unittest.TestCase):
    def test_no_song_twice(self):
        songs = [a_song("one"), a_song("two", title="Song (Unplugged)"), a_song("three", title="Another"), a_song("four", title="More")]
        rows = {i: row(i) for i in ("one", "two", "three", "four")}
        self.assertEqual(collection.twins(songs, rows), {"two": "one"})
        rows["four"]["audio"] = rows["three"]["audio"]
        self.assertEqual(collection.twins(songs, rows), {"two": "one", "four": "three"})

    def test_no_artist_in_two_splits(self):
        songs = [a_song("one"), a_song("two", artist="Á", split="test"), a_song("three", artist="B")]
        self.assertEqual(collection.split_artists(songs), {"a": ["test", "train"]})


class Better(unittest.TestCase):
    """The search for another video, without YouTube."""
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.data = Path(d.name)
        (self.data / "a-song.gp").write_text("tab")
        (self.data / "a-song.m4a").write_text("old")
        self.link = {"id": "a-song", "url": "https://www.youtube.com/watch?v=old", "title": "Song"}
        self.asked = []

    def look(self, heard, tab=None):
        """`heard`: {video: the numbers that differ from a good one's}"""
        def search(query):
            return [{"id": i, "title": f"A Song {i}", "channel": "A", "duration": 121} for i in heard if i != "old"]

        def download(video, folder):
            self.asked.append(video["id"])
            (folder / f"{video['id']}.m4a").write_text(video["id"])
            return folder / f"{video['id']}.m4a"

        def listen(tab, song, video, audio, folder):
            return {k: {**GOOD, **heard[video["id"]]}[k] for k in GOOD if k not in of_tab.measure(a_tab())}
        with mock.patch.object(tabs, "read", return_value=tab or a_tab()):
            return check.check(a_song(), self.link, self.data, None, search, download, listen)

    def test_a_good_video_is_kept(self):
        got, link, tried = self.look({"old": {}, "new": {}})
        self.assertEqual((limits.broken(got), link, tried, self.asked), ([], None, [], []))

    def test_the_best_other_video_takes_its_place(self):
        got, link, tried = self.look({"old": {"length": 40}, "short": {"jump": 9}, "good": {}, "best": {"heard": 0.9}})
        self.assertEqual((limits.broken(got), link["url"][-4:], got["heard"]), ([], "best", 0.9))
        self.assertEqual((self.data / "a-song.m4a").read_text(), "best")
        self.assertEqual((self.data / "replaced" / "a-song.m4a").read_text(), "old")
        self.assertEqual([t["why"] == "" for t in tried], [False, True, True])

    def test_a_known_video_whose_file_is_gone_is_fetched_first(self):
        (self.data / "a-song.m4a").unlink()
        self.link.update(channel="A", seconds="121")
        got, link, tried = self.look({"old": {"heard": 0.95}, "new": {}})
        self.assertEqual((limits.broken(got), self.asked[0], link["url"][-3:]), ([], "old", "old"))

    def test_a_recording_put_aside_comes_back_with_its_song(self):
        intake.put_aside("a-song", self.data)
        self.assertIsNone(recordings.file_of("a-song", self.data))
        intake.bring_back("a-song", self.data)
        self.assertEqual(recordings.file_of("a-song", self.data).read_text(), "old")

    def test_none_is_better(self):
        got, link, tried = self.look({"old": {"length": 40}, **{f"v{i}": {"heard": 0.1} for i in range(9)}})
        self.assertEqual((len(limits.broken(got)), link, len(tried)), (1, None, check.MORE))
        self.assertEqual((self.data / "a-song.m4a").read_text(), "old")

    def test_no_video_helps_a_bad_tab(self):
        got, link, tried = self.look({"old": {}, "new": {}}, a_tab(track("Lead"), track("Rhythm")))
        self.assertEqual((limits.broken(got, "tab"), self.asked), (["2 guitars in the tab, it must be one"], []))


class TheGate(unittest.TestCase):
    def test_only_songs_that_passed(self):
        rows = {"good": row("good"), "bad": row("bad", guitars=2), "old": row("old", measured_by="before"), "bare": row("bare", audio="")}
        self.assertEqual({i: bool(passes.why_not(i, rows)) for i in (*rows, "new")},
                         {"good": False, "bad": True, "old": True, "bare": True, "new": True})
        passes.demand(["good"], "a test", rows)
        for i in ("bad", "old", "bare", "new"):
            self.assertRaisesRegex(passes.NotAdmitted, i, passes.demand, ["good", i], "a test", rows)

    def test_a_changed_file_has_to_pass_again(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "a.gp"
            file.write_text("one")
            rows = {"a-song": row(tab=passes.fingerprint(file))}
            self.assertEqual(passes.same_file("a-song", file, "tab", rows), file)
            file.write_text("another")
            self.assertRaises(passes.NotAdmitted, passes.same_file, "a-song", file, "tab", rows)

    def test_the_song_list_and_models_ask_for_a_pass(self):
        song = a_song()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(catalog, "listed", return_value=[song]):
            for rows, fine in (({"a-song": row()}, True), ({"a-song": row(heard=0.2)}, False), ({}, False)):
                with mock.patch.object(passes, "load", return_value=rows):
                    for use in (catalog.load, catalog.train_songs, lambda: catalog.keep_learned("m", [song], Path(d) / "learned.json")):
                        use() if fine else self.assertRaises(passes.NotAdmitted, use)

    def test_a_song_that_fails_leaves_and_a_better_file_brings_it_back(self):
        with tempfile.TemporaryDirectory() as d:
            data, waiting, good, bad = Path(d), Path(d) / "waiting.csv", a_song("good"), a_song("bad", title="Other")
            for s in (good, bad):
                (data / f"{s.id}.gp").write_text(f"tab of {s.id}")
            rows = {"good": row("good"), "bad": row("bad", guitars=3)}
            with mock.patch.object(passes, "load", side_effect=lambda: rows):
                kept, lines = check.prune([good, bad], data, waiting)
                self.assertEqual((kept, len(lines), catalog.listed(waiting)), ([good], 1, [bad]))
                self.assertTrue((data / "not-admitted" / "bad.gp").exists())
                self.assertEqual(check.prune([good, bad], data, waiting), ([good], []))  # it still waits, without a word
                rows["bad"] = row("bad")
                self.assertEqual((check.prune([good, bad], data, waiting), catalog.listed(waiting)), (([good, bad], []), []))

    def test_when_a_song_is_checked_again(self):
        with tempfile.TemporaryDirectory() as d:
            tab, audio = Path(d) / "a.gp", Path(d) / "a.m4a"
            tab.write_text("tab"), audio.write_text("audio")
            prints = {"tab": passes.fingerprint(tab), "audio": passes.fingerprint(audio)}
            settled = lambda **more: passes.settled("a-song", tab, audio, {"a-song": row(**{**prints, **more})})
            self.assertTrue(settled())
            self.assertTrue(settled(heard=0.1))                # it fails, and would again
            self.assertTrue(settled(audio="", guitars=2))      # its tab fails: no recording was looked at
            self.assertFalse(settled(audio=""))                # no recording yet
            self.assertFalse(settled(measured_by="before"))
            tab.write_text("a better tab")
            self.assertFalse(settled())

    def test_saving_keeps_the_numbers(self):
        with tempfile.TemporaryDirectory() as d:
            good, failed = Path(d) / "passes.csv", Path(d) / "failed.csv"
            passes.save({"a-song": row(), "bad": row("bad", guitars=2)}, good, failed)
            self.assertEqual(passes.why_not("a-song", passes.load(good)), [])
            self.assertEqual((set(passes.load(good)), set(passes.load(failed))), ({"a-song"}, {"bad"}))  # not even its name is committed

    def test_only_songs_that_passed_are_in_the_repository(self):
        ids = {s.id for s in catalog.load()}
        self.assertEqual(set(passes._read(str(passes.FILE), 0)), ids)
        self.assertNotIn(REPO / "benchmark" / "waiting.csv", list((REPO / "benchmark").iterdir()))

    def test_nothing_goes_round_the_gate(self):
        """Only the code that takes in and checks songs may see songs that haven't passed."""
        may = {"benchmark/catalog.py", "benchmark/intake.py", "benchmark/recordings.py", "benchmark/__main__.py", "benchmark/admission/check.py",
               "benchmark/admission/isolated.py", "benchmark/admission/parts.py"}
        files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "*.py"], cwd=REPO, capture_output=True, text=True).stdout.split()
        around = re.compile(r"\bfile_of\(|\.listed\(|catalog\.SONGS|NotAdmitted\b|open\([^)]*songs\.csv")
        found = [f for f in files if f not in may and "/tests/" not in f and f != "benchmark/admission/passes.py"
                 and (REPO / f).exists() and around.search((REPO / f).read_text(encoding="utf-8"))]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
