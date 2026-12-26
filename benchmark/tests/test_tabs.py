import json
import re
import struct
import tempfile
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path

from .. import catalog, intake, recordings, tabs


def gp(path, bars, tempos=("0 0 60 2 false",), capo=0, tuning="40 45 50 55 59 64", minor=False, sharps=0, track="Guitar",
       pickup=False):
    """Write a small .gp. A bar: (time, extra xml, chord id or None, [(rhythm id, midi, string, fret, tie)])."""
    masters, bar_xml, voices, beats, notes = [], [], [], [], []
    for i, (time, extra, chord, played) in enumerate(bars):
        masters.append(f"<MasterBar><Key><AccidentalCount>{sharps}</AccidentalCount><Mode>"
                       f"{'Minor' if minor else 'Major'}</Mode></Key><Time>{time}</Time><Bars>{i}</Bars>{extra}</MasterBar>")
        bar_xml.append(f'<Bar id="{i}"><Voices>{i} -1 -1 -1</Voices></Bar>')
        ids = []
        for j, (rhythm, midi, string, fret, tie) in enumerate(played):
            n = len(notes)
            notes.append(f'<Note id="{n}">{"<Tie origin=%sfalse%s destination=%strue%s/>" % (*chr(34) * 4,) if tie else ""}'
                         f'<Properties><Property name="Fret"><Fret>{fret}</Fret></Property><Property name="Midi">'
                         f'<Number>{midi}</Number></Property><Property name="String"><String>{string}</String>'
                         f'</Property></Properties></Note>')
            head = f"<Chord>{chord}</Chord>" if chord is not None and j == 0 else ""
            ids.append(str(len(beats)))
            beats.append(f'<Beat id="{len(beats)}">{head}<Rhythm ref="{rhythm}"/><Notes>{n}</Notes></Beat>')
        voices.append(f'<Voice id="{i}"><Beats>{" ".join(ids)}</Beats></Voice>')
    marks = "".join("<Automation><Type>Tempo</Type><Bar>{}</Bar><Position>{}</Position><Value>{} {}</Value>"
                    "<Linear>{}</Linear></Automation>".format(*t.split()) for t in tempos)
    fifth = '<Degree interval="Fifth" alteration="Perfect" omitted="false"/>'
    items = "".join(f'<Item id="{k}" name="{name}"><Chord><KeyNote step="{name[0]}" accidental="Natural"/>'
                    f'<BassNote step="{bass}" accidental="Natural"/>{deg}</Chord></Item>' for k, (name, bass, deg) in
                    enumerate([("G", "G", '<Degree interval="Third" alteration="Major" omitted="false"/>' + fifth),
                               ("Em7", "E", '<Degree interval="Seventh" alteration="Minor" omitted="false"/>' + fifth),
                               ("C/G", "G", '<Degree interval="Third" alteration="Major" omitted="false"/>' + fifth)]))
    anacrusis = "<Anacrusis/>" if pickup else ""
    xml = (f"<GPIF><Score><Title>T</Title><Artist>A</Artist><Album/></Score><MasterTrack>{anacrusis}<Automations>{marks}"
           f"</Automations></MasterTrack><Tracks><Track id='0'><Name>{track}</Name><Property name='CapoFret'><Fret>{capo}"
           f"</Fret></Property><Property name='Tuning'><Pitches>{tuning}</Pitches></Property><Items>{items}</Items>"
           f"</Track></Tracks><MasterBars>{''.join(masters)}</MasterBars><Bars>{''.join(bar_xml)}</Bars>"
           f"<Voices>{''.join(voices)}</Voices><Beats>{''.join(beats)}</Beats><Notes>{''.join(notes)}</Notes><Rhythms>"
           '<Rhythm id="0"><NoteValue>Whole</NoteValue></Rhythm><Rhythm id="1"><NoteValue>Half</NoteValue></Rhythm>'
           '<Rhythm id="2"><NoteValue>Half</NoteValue><AugmentationDot count="1"/></Rhythm><Rhythm id="3"><NoteValue>'
           'Quarter</NoteValue><PrimaryTuplet><Num>3</Num><Den>2</Den></PrimaryTuplet></Rhythm></Rhythms></GPIF>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Content/score.gpif", xml)
    return path


G = (0, 55, 3, 0, False)
START, END = '<Repeat start="true" end="false" count="0"/>', '<Repeat start="false" end="true" count="2"/>'


class Tabs(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def read(self, *a, **k):
        return tabs.read(gp(self.dir / "x.gp", *a, **k))

    def heads(self, *extras):
        """The bars played, by number, when each has the given markings."""
        t = self.read([("4/4", f"<Section><Text>{i}</Text></Section>{x}", 0, [G]) for i, x in enumerate(extras)])
        return "".join(b.section for b in t.bars)

    def test_playing_order(self):
        self.assertEqual(self.heads("", START, END, ""), "012123")
        self.assertEqual(self.heads(START, "<AlternateEndings>1</AlternateEndings>" + END,
                                    "<AlternateEndings>2</AlternateEndings>", ""), "01023")
        self.assertEqual(self.heads("", "<Directions><Target>Fine</Target></Directions>",
                                    "<Directions><Jump>DaCapoAlFine</Jump></Directions>"), "01201")
        self.assertEqual(self.heads("", "<Directions><Target>Segno</Target></Directions>",
                                    "<Directions><Jump>DaCoda</Jump></Directions>",
                                    "<Directions><Jump>DaSegnoAlCoda</Jump></Directions>",
                                    "<Directions><Target>Coda</Target></Directions>"), "0123124")

    def test_time_follows_the_tempo(self):
        t = self.read([("4/4", "", 0, [G]), ("4/4", "", 0, [G]), ("6/8", "", 0, [G])],
                      ["0 0 60 2 false", "1 0.5 120 2 false", "2 0 60 3 false"])
        self.assertEqual([round(b.end, 3) for b in t.bars], [4.0, 7.0, 9.0])
        glide = self.read([("4/4", "", 0, [G]), ("4/4", "", 0, [G])], ["0 0 60 2 true", "1 0 120 2 false"])
        self.assertAlmostEqual(glide.bars[0].end, 2.7726, 3)  # 4 ln 2

    def test_pickup_moves_notes_and_tempo_but_not_meter(self):
        bars = [("4/4", "", 0, [(1, 55, 3, 0, False)]), ("4/4", "", 1, [G])]
        t = self.read(bars, ["0 0 60 2 false", "1 0 120 2 false"], pickup=True)
        self.assertEqual(t.bars[0].meter, "4/4")
        self.assertEqual((t.tracks[0].notes[1].start, t.chords[1][0], t.duration), (2, 2, 4))
        self.assertEqual(self.read(bars).bars[1].start, 4)

    def test_chords_sound_a_capo_higher(self):
        bars = [("4/4", "", 0, [(0, 57, 3, 0, False)]), ("4/4", "", 1, [(0, 54, 2, 2, False)]),
                ("4/4", "", 2, [(0, 57, 3, 0, False)])]
        t = self.read(bars, capo=2)
        self.assertEqual([c[2] for c in t.chords], ["A:(1,3,5)", "F#:(1,b3,5,b7)", "D:(1,3,5)/5"])
        self.assertEqual((t.names, t.shift, tabs.traits(t)["capo"]), (["G", "Em7", "C/G"], 2, "yes"))

    def test_written_chords_that_already_sound(self):
        # capo 2, but the names are what sounds: the notes are those of G, E minor and C
        bars = [("4/4", "", 0, [(0, 59, 3, 2, False)]), ("4/4", "", 1, [(0, 64, 5, 0, False)]),
                ("4/4", "", 2, [(0, 60, 4, 0, False)])]
        self.assertEqual(self.read(bars, capo=2).shift, 0)

    def test_notes(self):
        t = self.read([("4/4", "", 0, [(1, 55, 3, 0, False), (1, 55, 3, 0, True)]), ("4/4", "", 0, [(3, 57, 3, 2, False)] * 3)])
        self.assertEqual([(round(n.start, 2), round(n.end, 2), n.fret) for n in t.tracks[0].notes],
                         [(0, 4, 0), (4, 4.67, 2), (4.67, 5.33, 2), (5.33, 6, 2)])

    def test_gpx_is_the_same_score(self):
        old = gp(self.dir / "x.gp", [("4/4", "", 0, [(0, 57, 3, 0, False)]), ("4/4", "", 1, [(0, 54, 2, 2, False)])], capo=2)
        with zipfile.ZipFile(old) as z:
            xml = z.read("Content/score.gpif")
        # as Guitar Pro 6 writes it: no pitches, 4 KB blocks, the file's own ones not in a row
        bare = re.sub(rb'<Property name="Midi">.*?</Property>', b"", xml)
        parts = [bare[i:i + 4096].ljust(4096, b"\0") for i in range(0, len(bare), 4096)]
        blocks = [3 + 2 * i for i in range(len(parts))]
        entry = (b"\2\0\0\0" + b"score.gpif".ljust(136, b"\0") + struct.pack("<I", len(bare)) + b"\0" * 4
                 + struct.pack(f"<{len(blocks) + 1}I", *blocks, 0))
        data = bytearray(4096 * (max(blocks) + 1))
        data[8192:8192 + len(entry)] = entry
        for n, p in zip(blocks, parts):
            data[4096 * n:4096 * (n + 1)] = p
        (self.dir / "x.gpx").write_bytes(b"BCFS" + data)
        self.assertEqual(tabs.read(self.dir / "x.gpx"), tabs.read(old))

    def test_what_is_sure(self):
        def tab(names, notes, **k):
            return self.read([("4/4", "", c, [(0, m, 0, 0, False)]) for c, m in zip(names, notes)], **k)
        good = tab([0, 1, 2] * 4, [55, 52, 48] * 4)
        self.assertEqual(tabs.sure_chords(good), good.chords)
        self.assertIsNone(tabs.sure_chords(tab([0, 1, 2] * 4, [56, 53, 49] * 4)))   # a semitone off
        self.assertIsNone(tabs.sure_chords(tab([None] * 4, [55] * 4)))
        said = lambda k: {"extra": {"ug": {"view": {"meta": {"tonality": k}}}}}
        self.assertEqual(intake.true_key(good, said("Em")), ("E minor", True))    # C major: never set
        g = self.read([("4/4", "", 0, [(0, m, 0, 0, False)]) for m in (55, 59, 62, 55)], sharps=1)
        self.assertEqual(intake.true_key(g, said("G")), ("G major", True))
        self.assertEqual(intake.true_key(g, said("Em")), ("E minor", True))
        self.assertEqual(intake.true_key(g, said("Ab")), ("G major", True))
        self.assertEqual(intake.true_key(g, {})[1], False)
        self.assertEqual(intake.song_id("https://x.com/tab/r-e-m-/drive-official-1"), "r-e-m-drive")

    def test_traits(self):
        t = self.read([("6/8", "", 0, [(2, 55, 3, 0, False)])] * 9 + [("4/4", "", 0, [G])], ["0 0 105 2 false"],
                      tuning="38 45 50 55 59 64", minor=True, sharps=-3)
        self.assertEqual(tabs.traits(t), {"meter": "6/8", "key": "C minor", "bpm": 70, "tuning": "drop", "capo": "no"})
        self.assertEqual(tabs.meter(self.read([("4/4", "", 0, [G]), ("3/4", "", 0, [G])])), "mixed")
        for pitches, name in {(39, 44, 49, 54, 58, 63): "half-step down", (36, 43, 48, 53, 57, 62): "drop",
                              (38, 43, 50, 55, 59, 62): "open/other", (35, 40, 45, 50, 55, 59, 64): "7 or 8 strings",
                              (36, 41, 46, 51, 55, 60): "lower"}.items():
            self.assertEqual(tabs.tuning(pitches), name)

    def test_older_files(self):
        try:
            import guitarpro as gpro
        except ImportError:
            self.skipTest("needs PyGuitarPro")
        song = gpro.Song(tempo=60)
        track = song.tracks[0]
        track.offset, track.strings[-1].value = 2, 38
        voice = track.measures[0].voices[0]
        for string, fret in ((6, 0), (1, 3)):
            beat = gpro.Beat(voice, start=960 * (1 + len(voice.beats)), status=gpro.BeatStatus.normal)
            beat.notes.append(gpro.Note(beat, value=fret, string=string, type=gpro.NoteType.normal))
            voice.beats.append(beat)
        gpro.write(song, str(self.dir / "x.gp5"))
        tab = tabs.read(self.dir / "x.gp5")
        self.assertEqual((tab.tracks[0].tuning, tab.tracks[0].capo), ((38, 45, 50, 55, 59, 64), 2))
        self.assertEqual([(n.start, n.string, n.fret, n.midi) for n in tab.tracks[0].notes], [(0, 0, 0, 40), (1, 5, 3, 69)])

    def test_a_compressed_gpx(self):
        bits = "0" + "10" + f"{ord('a'):08b}" + "1" + "0010" + "10" + "10"  # "a" as it is, then one from one back
        data = int(bits.ljust(-(-len(bits) // 8) * 8, "0"), 2).to_bytes(-(-len(bits) // 8), "big")
        self.assertEqual(tabs._unpacked((2).to_bytes(4, "little") + data), b"aa")

    def test_import(self):
        songs = [next(s for s in catalog.load() if s.split == "train")]
        artist, title = songs[0].id.split("-", 1)
        gp(self.dir / "some name.gp", [("3/4", "", 0, [(2, 55, 3, 0, False)])], sharps=1)
        url = f"https://tabs.ultimate-guitar.com/tab/{artist}/{title}-official-1"
        (self.dir / "some name.gp.meta.json").write_text(json.dumps({"source_url": url}))
        gp(self.dir / "alone.gp", [("4/4", "", 0, [G])])
        (self.dir / "broken.gp").write_text("not a tab")
        (self.dir / "broken.gp.meta.json").write_text(json.dumps({"source_url": url}))
        data = self.dir / "data"
        [new], lines = intake.take(songs, self.dir, data)
        self.assertEqual((new.meter, new.key, new.bpm, new.traits, new.year), ("3/4", "G major", 60, "file", songs[0].year))
        self.assertEqual(sorted(f.name for f in data.iterdir()), [f"{new.id}.gp", f"{new.id}.json"])
        self.assertEqual(sum("skipped" in x for x in lines), 2)

    def test_import_from_a_folder_for_each_song(self):
        some = [s for s in catalog.load() if s.split == "train"][:2]
        for s in some:
            folder = self.dir / "songs" / f"{s.artist} - {s.title}".replace("/", "-")
            folder.mkdir(parents=True)
            gp(folder / "tab.gp", [("4/4", "", 0, [G])])
            (folder / "tab.gp.meta.json").write_text(json.dumps({"id": s.id}))
            (folder / "audio_file_link.txt").write_text("https://example.com")
        data = self.dir / "data"
        new, lines = intake.take(some, self.dir / "songs", data)
        self.assertEqual(([s.traits for s in new], len(lines)), (["file", "file"], 2))
        self.assertEqual(sorted(f.name for f in data.iterdir()), sorted(f"{s.id}.{e}" for s in some for e in ("gp", "json")))

    def test_a_song_without_a_guitar(self):
        note, rest = ("4/4", "", 0, [G]), ("4/4", "", 0, [])
        share = lambda bars, **more: tabs.guitar_share(tabs.read(gp(self.dir / "t.gp", bars, **more)))
        self.assertEqual(share([note, note, rest, rest]), 0.5)
        self.assertEqual(share([note] * 4, track="@$Chords$@"), 0.0)       # what a tab without guitar comes with
        self.assertEqual(share([note] * 4, tuning="33 38 43 50 55"), 0.0)  # five strings
        self.assertEqual(intake.tabs.traits(tabs.read(self.dir / "t.gp"))["capo"], "no")  # it can be read, and the checklist fails it

    def test_a_better_tab_is_lined_up_again(self):
        song = next(s for s in catalog.load() if s.split == "train")
        data, folder = self.dir / "data", self.dir / "new"
        (data / "runs" / song.id).mkdir(parents=True), folder.mkdir()
        timing = data / "runs" / song.id / "timing.npz"
        for bars, there in ((1, False), (1, True), (2, False)):  # the first one, the same again, a changed one
            timing.write_text("where it lies") if there or bars == 2 else None
            gp(folder / "a.gp", [("4/4", "", 0, [G])] * bars)
            (folder / "a.json").write_text(json.dumps({"id": song.id}))
            intake.take([song], folder, data)
            self.assertEqual(timing.exists(), there)

    def test_recordings(self):
        song = replace(catalog.load()[0], id="bob-dylan-masters-of-war", artist="Bob Dylan", title="Masters Of War")
        gp(self.dir / f"{song.id}.gp", [("4/4", "", 0, [G])] * 25)  # 100 seconds
        def video(i, title, seconds, channel="Bob Dylan"):
            return {"id": i, "title": title, "channel": channel, "duration": seconds}
        found = [video("live", "Masters Of War (Live)", 100), video("long", "Masters Of War", 400),
                 video("else", "Desperado", 100), video("other", "Masters Of War", 100, "Some Band"),
                 video("gone", "Masters Of War", 101), video("wrong", "Masters Of War", 102),
                 video("right", "Masters Of War", 103), video("late", "Masters Of War", 104)]
        asked = []
        def download(v, folder):
            asked.append(v["id"])
            f = Path(folder) / f"{v['id']}.m4a"
            f.write_text(v["id"])
            return None if v["id"] == "gone" else f
        def align(tab, audio):
            return type("Fit", (), {"sure": audio.stem == "right", "score": 5.0})
        row, _ = recordings.find(song, None, self.dir, lambda q: found, download, align)
        self.assertEqual((asked, row["confidence"], row["url"][-5:]), (["gone", "wrong", "right"], "confirmed", "right"))
        self.assertEqual(recordings.audio_of(song.id, self.dir).read_text(), "right")
        row, line = recordings.find(song, None, self.dir, lambda q: found[:1], download, align)
        self.assertEqual(row["confidence"], "none")
        self.assertIn("!", line)
        row, line = recordings.find(song, None, self.dir, lambda q: found[4:5], download, align)
        self.assertIsNone(row)  # the only one can't be downloaded today: not "none" either

        def blocked(v, folder):
            raise recordings.Blocked("sign in")
        with self.assertRaises(recordings.Blocked):  # not "none": it is looked for again another day
            recordings.find(song, None, self.dir, lambda q: found, blocked, align)

    def test_supplied_recording_needs_a_sure_alignment_without_redownloading(self):
        song = next(s for s in catalog.load() if s.split == "train")
        gp(self.dir / f"{song.id}.gp", [("4/4", "", 0, [G])] * 25)
        audio = self.dir / f"{song.id}.m4a"
        audio.touch()
        given = {"id": song.id, "confidence": "given"}
        for sure in (False, True):
            def align(tab, path):
                self.assertEqual(path, audio)
                return type("Fit", (), {"sure": sure, "score": float(sure)})
            row, _ = recordings.find(song, given, self.dir, self.fail, self.fail, align)
            self.assertEqual(row["confidence"], "confirmed" if sure else "given")


if __name__ == "__main__":
    unittest.main()
