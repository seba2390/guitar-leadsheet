"""Read a Guitar Pro file (.gp of version 7 and 8, .gpx of version 6, older ones with `oldtabs`) into what the engine
is measured on: bars, chords and notes, in the order they are played and in seconds of the tab's own tempo."""
import bisect
import math
import re
import statistics
import struct
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field, replace

from .catalog import _SPELLED, METERS, PITCHES

MAX_SIZE = 200_000_000  # bytes unpacked; a real tab is a few MB
NOTE_VALUES = {"Long": 16, "DoubleWhole": 8, "Whole": 4, "Half": 2, "Quarter": 1, "Eighth": 1 / 2, "16th": 1 / 4,
               "32nd": 1 / 8, "64th": 1 / 16, "128th": 1 / 32, "256th": 1 / 64}
TEMPO_UNITS = {"1": 0.5, "2": 1.0, "3": 1.5, "4": 2.0, "5": 3.0}  # quarters in the note the tempo counts
STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCIDENTALS = {"DoubleFlat": -2, "Flat": -1, "Natural": 0, "Sharp": 1, "DoubleSharp": 2}
STANDARD = (40, 45, 50, 55, 59, 64)
MAJOR = [("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F"), ("C", "G", "D", "A", "E", "B", "F#", "C#")]
MINOR = [("Ab", "Eb", "Bb", "F", "C", "G", "D"), ("A", "E", "B", "F#", "C#", "G#", "D#", "A#")]
_DEGREES = {"Second": (2, {"Minor": "b2", "Major": "2", "Augmented": "#2"}),
            "Third": (3, {"Minor": "b3", "Major": "3"}),
            "Fourth": (4, {"Diminished": "b4", "Perfect": "4", "Augmented": "#4"}),
            "Fifth": (5, {"Diminished": "b5", "Perfect": "5", "Augmented": "#5"}),
            "Sixth": (6, {"Minor": "b6", "Major": "6"}),
            "Seventh": (7, {"Diminished": "bb7", "Minor": "b7", "Major": "7"}),
            "Ninth": (9, {"Minor": "b9", "Major": "9", "Augmented": "#9"}),
            "Eleventh": (11, {"Diminished": "b11", "Perfect": "11", "Augmented": "#11"}),
            "Thirteenth": (13, {"Minor": "b13", "Major": "13"})}
_BASS = ("1", "b2", "2", "b3", "3", "4", "b5", "5", "b6", "6", "b7", "7")


@dataclass
class Bar:
    start: float  # seconds
    end: float
    meter: str
    key: str      # as written
    section: str  # the heading that starts here, or ""


@dataclass
class Note:
    start: float
    end: float
    string: int  # 0: the lowest
    fret: int    # counted from the capo
    midi: int    # as it sounds


@dataclass
class Track:
    name: str
    tuning: tuple  # MIDI pitches of the open strings, lowest first
    capo: int
    notes: list = field(default_factory=list)
    program: int = None  # its General MIDI sound: 24 to 31 are guitars


@dataclass
class Tab:
    title: str
    artist: str
    album: str
    bars: list
    tempos: list  # (seconds, quarter notes per minute)
    chords: list  # (start, end, label): as sounding, labels as in mir_eval ("G:(1,3,5)/3")
    names: list   # the chord names as written, one per chord
    shift: int    # semitones from the written chord names to what sounds
    tracks: list
    spans: tuple = None  # ((start, end), ...) of what was admitted of the song; None: all of it

    @property
    def duration(self):
        return self.bars[-1].end


def _gpx(data):
    """The score inside a .gpx: a small file system in 4 KB blocks, each file a list of its blocks."""
    data, size, at = data[4:], 0x1000, 0x1000
    while at + 0x94 < len(data):
        if data[at:at + 4] == b"\2\0\0\0":
            name = data[at + 4:at + 131].split(b"\0")[0]
            length, = struct.unpack_from("<I", data, at + 0x8C)
            blocks = []
            for n, in struct.iter_unpack("<I", data[at + 0x94:at + size]):
                if n == 0:
                    break
                blocks.append(n)
            if name == b"score.gpif":
                return b"".join(data[n * size:(n + 1) * size] for n in blocks)[:min(length, MAX_SIZE)]
            at = max([at // size, *blocks]) * size
        at += size
    raise ValueError("no score in the .gpx")


def _unpacked(data):
    """A compressed .gpx, without its first four bytes: its size, then bits. After a 1 comes how far back and how much to
    repeat of what is already there, after a 0 a few bytes as they are."""
    size, bits, at = struct.unpack("<I", data[:4])[0], int.from_bytes(data[4:], "big"), 8 * len(data[4:])
    if size > MAX_SIZE:
        raise ValueError("too large to be a tab")
    text, at = bin(bits)[2:].zfill(at), 0
    out = bytearray()
    while len(out) < size and at < len(text):
        again, at = text[at] == "1", at + 1
        if again:
            n = int(text[at:at + 4], 2)
            back, many = (int(text[k:k + n][::-1], 2) for k in (at + 4, at + 4 + n))
            at += 4 + 2 * n
            if not 0 < back <= len(out):
                raise ValueError("a broken .gpx")
            start = len(out) - back
            out += out[start:start + min(back, many)]
        else:
            many, at = int(text[at:at + 2][::-1], 2), at + 2
            out += bytes(int(text[k:k + 8], 2) for k in range(at, at + 8 * many, 8))
            at += 8 * many
    return bytes(out)


def _score(path):
    with open(path, "rb") as f:
        head = f.read(4)
        if head == b"BCFS":
            return ET.fromstring(_gpx(head + f.read(MAX_SIZE)))
        if head == b"BCFZ":
            return ET.fromstring(_gpx(_unpacked(f.read(MAX_SIZE))))
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("Content/score.gpif")
        if info.file_size > MAX_SIZE:
            raise ValueError(f"{path}: too large to be a tab")
        return ET.fromstring(z.read(info))


def _play_order(masters):
    """Bar numbers in the order they are played: repeats, endings, D.C./D.S. and codas."""
    marks, jumps, endings = {}, {}, {}
    for i, m in enumerate(masters):
        for d in m.findall("Directions/*"):
            (marks if d.tag == "Target" else jumps).setdefault((d.text or "").strip(), i)
        endings[i] = {int(x) for x in (m.findtext("AlternateEndings") or "").split()}
    jump_at = {i: name for name, i in jumps.items()}
    order, i, start, turn, jumped, until = [], 0, 0, 1, set(), None
    while i < len(masters) and len(order) < 5000:
        rep = masters[i].find("Repeat")
        if rep is not None and rep.get("start") == "true" and start != i:
            start, turn = i, 1
        if endings[i] and turn not in endings[i] and until is None:
            i += 1
            continue
        order.append(i)
        if rep is not None and rep.get("end") == "true" and until is None:
            if turn < int(rep.get("count") or 2):
                turn, i = turn + 1, start
                continue
            start, turn = i + 1, 1
        name = jump_at.get(i)
        if until == "Fine" and marks.get("Fine") == i:
            break
        if name in ("DaCoda", "DaDoubleCoda"):
            if until == name:
                i, until = marks.get(name[2:], len(masters)), "end"
                start, turn = i, 1
                continue
        elif name and name not in jumped:
            jumped.add(name)
            back = "SegnoSegno" if "SegnoSegno" in name else "Segno" if "Segno" in name else None
            i = marks.get(back, 0) if back else 0
            until = ("DaDoubleCoda" if name.endswith("DoubleCoda") else "DaCoda" if name.endswith("Coda")
                     else "Fine" if name.endswith("Fine") else "end")
            start, turn = i, 1
            continue
        i += 1
    return order


def _length(rhythm):
    q = NOTE_VALUES[rhythm.findtext("NoteValue")]
    dots = rhythm.find("AugmentationDot")
    if dots is not None:
        q *= 2 - 0.5 ** int(dots.get("count"))
    for tag in ("PrimaryTuplet", "SecondaryTuplet"):
        t = rhythm.find(tag)
        if t is not None:
            num, den = (int(t.get(k) or t.findtext(k.capitalize())) for k in ("num", "den"))
            q *= den / num
    return q


class _Clock:
    """Seconds at a place in a bar, from the tempo marks; `Linear` ones glide to the next."""

    def __init__(self, marks, lengths):
        self.marks, self.lengths = marks or [(0, 0.0, 120.0, False)], lengths

    def bar(self, i):
        """[(quarter, quarters per minute, the same at the next mark)] within bar i."""
        n, here = self.lengths[i], [(0.0, *self._at(i, 0.0))]
        here += [(p * n, *self._at(i, p)) for b, p, *_ in self.marks if b == i and p > 0]
        return here

    def _place(self, b, p):
        return sum(self.lengths[:b]) + p * self.lengths[b]

    def _at(self, i, p):
        k = max((k for k, m in enumerate(self.marks) if (m[0], m[1]) <= (i, p)), default=0)
        b, q, bpm, linear = self.marks[k]
        if not linear or k + 1 == len(self.marks):
            return bpm, 0.0
        b2, q2, bpm2, _ = self.marks[k + 1]
        a, z, x = self._place(b, q), self._place(b2, q2), self._place(i, p)
        slope = (bpm2 - bpm) / (z - a) if z > a else 0.0
        return bpm + slope * (x - a), slope

    def seconds(self, i, quarter):
        t, parts = 0.0, self.bar(i)
        for k, (q, bpm, slope) in enumerate(parts):
            end = min(quarter, parts[k + 1][0] if k + 1 < len(parts) else math.inf)
            if end <= q:
                break
            d = end - q
            t += 60 * d / bpm if abs(slope) < 1e-9 else 60 * math.log(1 + slope * d / bpm) / slope
        return t


def _step(e):
    return (STEPS[e.get("step")] + ACCIDENTALS.get(e.get("accidental"), 0)) % 12


def _filled(degrees, name):
    """The file lists only the tones in the diagram. The name says what a left-out third or fifth is."""
    kind = re.sub(r"^[A-G][#b]?", "", name).split("/")[0]
    have, dim = {d for _, d in degrees}, re.search(r"dim|°", kind)
    out = set(degrees)
    if not have & {"3", "b3"} and not re.search(r"sus|no ?3", kind) and kind != "5":
        out.add((3, "b3" if dim or re.match(r"m(?!aj)", kind) else "3"))
        if "2" not in kind:
            out.discard((2, "2"))
    if not have & {"5", "b5", "#5"} and "no5" not in kind:
        flat, sharp = dim or re.search(r"b5|-5|ø", kind), re.search(r"aug|#5|\+", kind)
        out.add((5, "b5" if flat else "#5" if sharp else "5"))
    return out


def _chord(item, shift):
    """A chord of the file as a mir_eval label, moved up `shift` semitones."""
    c = item.find("Chord")
    if c is None or c.find("KeyNote") is None:
        return "N" if re.fullmatch(r"\W*N\W*C\W*", item.get("name") or "", re.I) else "X"
    root, bass = _step(c.find("KeyNote")), c.find("BassNote")
    degrees = {(1, "1")}
    for d in c.findall("Degree"):
        if d.get("omitted") != "true" and d.get("interval") in _DEGREES:
            n, names = _DEGREES[d.get("interval")]
            if d.get("alteration") in names:
                degrees.add((n, names[d.get("alteration")]))
    degrees = _filled(degrees, item.get("name") or "")
    label = f"{PITCHES[(root + shift) % 12]}:({','.join(n for _, n in sorted(degrees))})"
    low = (_step(bass) - root) % 12 if bass is not None else 0
    return label + (f"/{_BASS[low]}" if low else "")


def _tones(label):
    """Pitch classes of a label made by _chord."""
    m = re.match(r"([A-G]#?):\((.*?)\)", label)
    if not m:
        return set()
    size = {"1": 0, "2": 2, "3": 4, "4": 5, "5": 7, "6": 9, "7": 11, "9": 2, "11": 5, "13": 9}
    return {(PITCHES.index(m[1]) + size[d.lstrip("b#")] - d.count("b") + d.count("#")) % 12 for d in m[2].split(",")}


def _shift(chords, tracks):
    """How far the written chords are below what sounds. Names follow the capo and sometimes a
    lowered tuning, so the choice is the one that fits the notes best; the capo wins a draw."""
    named = next((t for t in tracks if "Chords" in t.name), None) or (tracks[0] if tracks else None)
    if named is None:
        return 0
    capo, low = named.capo, 0
    if len(named.tuning) == 6 and len({a - b for a, b in zip(named.tuning, STANDARD)}) == 1:
        low = named.tuning[0] - STANDARD[0]
    options = list(dict.fromkeys([capo, 0, low, capo + low]))
    pitched = sorted((n for t in tracks if any(t.tuning) for n in t.notes), key=lambda n: n.start)

    def fit(s):
        i, hit, total = 0, 0.0, 0.0
        for a, b, item in chords:
            tones = _tones(_chord(item, s))
            while i < len(pitched) and pitched[i].start < a - 1e-6:
                i += 1
            for n in pitched[i:]:
                if n.start >= b - 1e-6:
                    break
                w = min(n.end, b) - n.start
                total += w
                hit += w * (n.midi % 12 in tones)
        return hit / total if total else 0.0

    fits = {s: fit(s) for s in options}
    best = max(fits.values())
    return next(s for s in options if fits[s] >= best - 0.02)


def read(path):
    if str(path).endswith((".gp3", ".gp4", ".gp5")):
        from . import oldtabs
        return oldtabs.read(path)
    root = _score(path)
    masters = root.findall("MasterBars/MasterBar")
    by_id = {tag: {x.get("id"): x for x in root.findall(f"{tag}s/{tag}")}
             for tag in ("Bar", "Voice", "Beat", "Note", "Rhythm")}
    lengths = {k: _length(r) for k, r in by_id["Rhythm"].items()}

    def length(beat):
        return 0.0 if beat.find("GraceNotes") is not None else lengths[beat.find("Rhythm").get("ref")]

    meters = [m.findtext("Time") for m in masters]
    quarters = [4 * int(a) / int(b) for a, b in (m.split("/") for m in meters)]
    if masters and root.find("MasterTrack/Anacrusis") is not None:
        # Voices play in parallel. Only a marked pickup can shorten the bar.
        pickup = 0.0
        for bar in masters[0].findtext("Bars").split():
            for voice in by_id["Bar"][bar].findtext("Voices").split():
                if voice != "-1":
                    beats = (by_id["Voice"][voice].findtext("Beats") or "").split()
                    pickup = max(pickup, sum(length(by_id["Beat"][i]) for i in beats))
        if 0 < pickup < quarters[0]:
            quarters[0] = pickup
    marks = []
    for a in root.findall("MasterTrack/Automations/Automation"):
        if a.findtext("Type") == "Tempo":
            bpm, unit = (a.findtext("Value").split() + ["2"])[:2]
            marks.append((int(a.findtext("Bar")), float(a.findtext("Position") or 0),
                          float(bpm) * TEMPO_UNITS.get(unit, 1.0), a.findtext("Linear") == "true"))
    clock = _Clock(sorted(marks), quarters)

    order, bars, tempos, t = _play_order(masters), [], [], 0.0
    for i in order:
        m = masters[i]
        sharps, minor = int(m.findtext("Key/AccidentalCount") or 0), m.findtext("Key/Mode") == "Minor"
        end = t + clock.seconds(i, quarters[i])
        names = MINOR if minor else MAJOR
        bars.append(Bar(t, end, meters[i], f"{names[1][sharps] if sharps >= 0 else names[0][sharps]} "
                        f"{'minor' if minor else 'major'}", (m.findtext("Section/Text") or "").strip()))
        tempos += [(t + clock.seconds(i, q), bpm) for q, bpm, _ in clock.bar(i)]
        t = end

    tracks, written = [], []
    for k, tr in enumerate(root.findall("Tracks/Track")):
        props = {}
        for p in tr.iter("Property"):
            props.setdefault(p.get("name"), p)
        tuning = tuple(map(int, (props["Tuning"].findtext("Pitches") or "").split())) if "Tuning" in props else ()
        capo = int(props["CapoFret"].findtext("Fret") or 0) if "CapoFret" in props else 0
        sound = tr.findtext("Sounds/Sound/MIDI/Program") or tr.findtext("GeneralMidi/Program")
        track = Track((tr.findtext("Name") or "").strip(), tuning, capo, program=int(sound) if sound else None)
        items = {x.get("id"): x for x in tr.iter("Item") if x.get("id") is not None and x.get("name") is not None}
        found, ringing = [], {}
        for i, bar in zip(order, bars):
            ids = masters[i].findtext("Bars").split()
            if k >= len(ids):
                continue
            for voice in by_id["Bar"][ids[k]].findtext("Voices").split():
                if voice == "-1":
                    continue
                q = 0.0
                for b in (by_id["Voice"][voice].findtext("Beats") or "").split():
                    beat = by_id["Beat"][b]
                    n = length(beat)
                    a, z = bar.start + clock.seconds(i, q), bar.start + clock.seconds(i, q + n)
                    chord = beat.findtext("Chord")
                    if chord in items:
                        found.append((a, items[chord]))
                    for x in () if not n else (beat.findtext("Notes") or "").split():
                        note = by_id["Note"][x]
                        p = {y.get("name"): y for y in note.findall("Properties/Property")}
                        if "String" not in p or "Fret" not in p or "Muted" in p:
                            continue
                        string, fret, tie = int(p["String"].findtext("String")), int(p["Fret"].findtext("Fret")), note.find("Tie")
                        if "Midi" in p:
                            midi = int(p["Midi"].findtext("Number"))
                        elif string < len(tuning):  # a .gpx doesn't say it
                            midi = tuning[string] + capo + fret
                        else:
                            continue
                        if tie is not None and tie.get("destination") == "true" and string in ringing:
                            ringing[string].end = z
                            continue
                        ringing[string] = Note(a, z, string, fret, midi)
                        track.notes.append(ringing[string])
                    q += n
        track.notes.sort(key=lambda n: (n.start, n.string))
        tracks.append(track)
        found.sort(key=lambda c: c[0])
        written.append(found)

    best = max(range(len(tracks)), key=lambda k: ("Chords" in tracks[k].name and bool(written[k]), len(written[k])))
    spans = []
    for a, item in written[best]:
        if spans and (a - spans[-1][0] < 1e-6 or item.get("name") == spans[-1][2].get("name")):
            continue
        if spans:
            spans[-1][1] = a
        spans.append([a, bars[-1].end, item])
    shift = _shift(spans, [tracks[best]] + tracks[:best] + tracks[best + 1:])
    chords = [(a, b, _chord(item, shift)) for a, b, item in spans]
    return Tab(*((root.findtext(f"Score/{x}") or "").strip() for x in ("Title", "Artist", "Album")), bars, tempos,
               chords, [item.get("name") for *_, item in spans], shift, tracks)


def _heard(tab, a, b, notes):
    """How long each pitch class sounds between a and b."""
    h = [0.0] * 12
    for n in notes:
        if n.start >= b:
            break
        h[n.midi % 12] += max(min(n.end, b) - max(n.start, a), 0)
    return h


def sure_chords(tab, enough=0.6):
    """The chords, with "X" (not scored) for a name that stays over more than four bars whose notes
    don't fit it: there the names stop, the chord doesn't. None when the tab has no names, one name
    covers most of the song, or the notes don't fit the names as a whole."""
    notes = sorted((n for t in tab.tracks if any(t.tuning) for n in t.notes), key=lambda n: n.start)
    bar, out = tab.duration / len(tab.bars), []
    fits = [0.0] * 12
    for a, b, label in tab.chords:
        h, tones = _heard(tab, a, b, notes), _tones(label)
        up = [sum(h[(p + k) % 12] for p in tones) for k in range(12)]
        fits = [f + u for f, u in zip(fits, up)]
        out.append((a, b, "X" if b - a > 4.5 * bar and up[0] < enough * sum(h) else label))
    known = [(b - a, *_tones(x)) for a, b, x in out if x != "X"]
    total = sum(sum(_heard(tab, a, b, notes)) for a, b, x in tab.chords if x not in ("X", "N"))
    if not known or max(k[0] for k in known) > 0.5 * tab.duration or not total:
        return None
    return out if fits[0] >= enough * total and fits[0] >= max(fits) - 0.05 * total else None


def key_fit(tab, name):
    """How well the notes fit a key, -1 to 1 (Temperley's profiles)."""
    h = _heard(tab, 0.0, tab.duration, sorted((n for t in tab.tracks if any(t.tuning) for n in t.notes),
                                               key=lambda n: n.start))
    tonic, mode = name.split()
    p = (5, 2, 3.5, 2, 4.5, 4, 2, 4.5, 2, 3.5, 1.5, 4) if mode == "major" else (5, 2, 3.5, 4.5, 2, 4, 2, 4.5, 3.5, 2, 1.5, 4)
    k = PITCHES.index(_SPELLED.get(tonic, tonic))
    return statistics.correlation(h, [p[(i - k) % 12] for i in range(12)]) if any(h) else 0.0


# ---------------------------------------------------------------- the columns of songs.csv

def _most(weights):
    return max(weights, key=weights.get)


def meter(tab, main=0.85):
    """The time signature most of the song is in; "mixed" when none has `main` of it. A few 2/4 bars
    within 4/4 don't count as a change."""
    exact, alike = Counter(), Counter()
    for b in tab.bars:
        m = b.meter if b.meter in METERS else "mixed"
        exact[m] += b.end - b.start
        alike[METERS[m]] += b.end - b.start
    top = _most(alike)
    if alike[top] < main * tab.duration:
        return "mixed"
    return _most({m: v for m, v in exact.items() if METERS[m] == top})


def key(tab):
    c = Counter()
    for b in tab.bars:
        c[b.key] += b.end - b.start
    return _most(c)


def bpm(tab):
    """Of the felt beat, half the song's time above it and half below."""
    ends = [t for t, _ in tab.tempos[1:]] + [tab.duration]
    felt = sorted((q, end - t) for (t, q), end in zip(tab.tempos, ends))
    half, middle = 0.0, felt[-1][0]
    for q, d in felt:
        half += d
        if half >= tab.duration / 2:
            middle = q
            break
    m = meter(tab)
    return round(middle / 1.5 if METERS[m] == "6/8" else middle)


def tuning(pitches):
    if len(pitches) >= 7:
        return "7 or 8 strings"
    d = [a - b for a, b in zip(pitches, STANDARD)]
    if len(set(d)) == 1:
        return {0: "standard", -1: "half-step down", -2: "whole-step down"}.get(d[0], "lower" if d[0] < 0 else "open/other")
    return "drop" if len(set(d[1:])) == 1 and d[0] == d[1] - 2 and d[1] <= 0 else "open/other"




def only(tab, number, spans):
    """The tab with one of its guitars alone, and nothing outside `spans`: ((start, end), ...) in seconds. The other fretted tracks
    are gone, as they are silent there; bars and tempo stay, as they say when, not what."""
    from .admission import passages
    main = tab.tracks[number - 1]
    away = [t for t in passages.rivals(tab) if t is not main]
    def clipped(notes):
        for n in notes:
            for a, b in spans:
                if a + passages.EDGE <= n.start < b - passages.EDGE:
                    yield replace(n, end=min(n.end, b))
                    break

    kept = [replace(t, notes=list(clipped(t.notes))) for t in tab.tracks if not any(t is x for x in away)]
    chords, names = [], []
    for (a, b, label), name in zip(tab.chords, tab.names):
        for x, y in spans:
            if min(b, y) - max(a, x) > 0.05:
                chords.append((max(a, x), min(b, y), label))
                names.append(name)
    order = sorted(range(len(chords)), key=lambda i: chords[i][0])
    main = next(k for k, t in enumerate([t for t in tab.tracks if not any(t is x for x in away)]) if t is main)
    kept[main].name, kept[main].program = "Guitar", 25  # so that `main_guitar` finds it, whatever the tab calls it
    return replace(tab, tracks=[kept[main]] + kept[:main] + kept[main + 1:], chords=[chords[i] for i in order],
                   names=[names[i] for i in order], spans=tuple(spans))


def main_guitar(tab):
    """The guitar that plays in the most bars, or None. Tabs write other instruments on six strings too, and
    where a song has no guitar they come with a track "@$Chords$@" of plain strumming that nobody plays."""
    def bars(t):
        return len({round(n.start, 1) // 2 for n in t.notes})
    sung = r"vocal|vox|voice|sing|choir|@\$"
    other = r"bass|drum|perc|piano|key|organ|synth|string|violin|viola|cello|horn|sax|trumpet|flute|brass"
    def guitar(t):
        if re.search(sung, t.name, re.I) or not t.notes:
            return False
        return t.program in range(24, 32) if t.program is not None else not re.search(other, t.name, re.I)
    return max((t for t in tab.tracks if len(t.tuning) >= 6 and all(t.tuning) and guitar(t)), key=bars, default=None)


def guitar_share(tab):
    """In how many of the bars its main guitar plays, 0 to 1."""
    g, starts = main_guitar(tab), [b.start for b in tab.bars]
    return len({bisect.bisect_right(starts, n.start + 0.01) for n in g.notes}) / len(starts) if g else 0.0


def traits(tab):
    g = main_guitar(tab)
    return {"meter": meter(tab), "key": key(tab), "bpm": bpm(tab),
            "tuning": tuning(g.tuning) if g else "standard", "capo": "yes" if g and g.capo else "no"}
