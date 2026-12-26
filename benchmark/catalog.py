"""songs.csv: one line per song. The only definition of what is in the benchmark.

`load`, `tab_of` and `recordings.audio_of` are the only ways to a song, and they give none that hasn't passed the checklist
of admission/. Don't read songs.csv or data/ past them."""
import csv
import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass, fields, replace
from pathlib import Path

from .admission import parts, passes

HERE = Path(__file__).resolve().parent
SONGS = HERE / "songs.csv"
SUPPLEMENT = HERE / "supplement.csv"  # songs with several guitars that teach by the passages in passages.csv; never scored
LEARNED = HERE / "learned.json"  # which songs each of the app's models learned from, since there is a train split
DATA = HERE / "data"  # the tab, .json and audio of each song; local, never committed
WAITING = DATA / "waiting.csv"  # songs that didn't pass the checklist, as in songs.csv: a better file brings them back. Local too

GENRES = {"rock": "Classic rock", "alt": "Alternative & indie", "metal": "Metal", "punk": "Punk & emo",
          "pop": "Pop", "folk": "Folk & singer-songwriter", "country": "Country", "blues": "Blues",
          "soul": "Soul, funk & disco", "jazz": "Jazz & standards", "reggae": "Reggae & ska", "latin": "Latin"}
METER_CLASSES = ("4/4", "3/4", "6/8", "odd")
METERS = {"4/4": "4/4", "2/4": "4/4", "2/2": "4/4", "3/4": "3/4", "6/8": "6/8", "9/8": "6/8", "12/8": "6/8",
          "5/4": "odd", "7/4": "odd", "7/8": "odd", "mixed": "odd"}
TUNINGS = ("standard", "half-step down", "whole-step down", "lower", "drop", "open/other", "7 or 8 strings")
SPLITS = ("train", "validation", "test")
TABS = (".gp", ".gpx", ".gp5", ".gp4", ".gp3")  # Guitar Pro 7 and 8, 6, and older
PARTS = ("even", "extra", "tuned")
UNSCORED = ("", "key", "chords", "key chords")
TRAITS = ("estimate", "file")
PITCHES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_SPELLED = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#", "Cb": "B", "E#": "F", "B#": "C", "Fb": "E"}


def pitch(key):
    """The tonic of "Db minor", spelled as in PITCHES."""
    name = key.split()[0]
    return _SPELLED.get(name, name)


@dataclass(frozen=True)
class Song:
    id: str           # artist-title, as in the link: bob-dylan-masters-of-war
    artist: str
    title: str
    genre: str        # a key of GENRES
    year: int | None  # first release of this recording; None: not known
    meter: str        # a key of METERS; "mixed": it changes within the song
    key: str          # "F# minor", as it sounds
    bpm: int          # of the beat that is felt: the dotted quarter in 6/8 and 12/8
    tuning: str       # one of TUNINGS
    capo: str         # "yes" or "no"
    split: str        # "train": models learn from it. "validation": to choose between versions. "test": for a release
    traits: str       # "estimate": a row just added, its tab not taken in yet. "file": meter to capo are read from the tab
    unscored: str = ""  # what its files don't say for sure: "key", "chords", "key chords" or ""
    part: str = "even"  # "tuned": picked because its tuning is rare. "even" and "extra" are of an older plan and mean the same

    @property
    def meter_class(self):
        return METERS[self.meter]

    @property
    def tonic(self):
        return pitch(self.key)

    @property
    def mode(self):
        return self.key.split()[1]

    @property
    def tempo_band(self):
        for top, name in ((70, "under 70"), (90, "70-89"), (110, "90-109"), (140, "110-139")):
            if self.bpm < top:
                return name
        return "140 and up"

    @property
    def decade(self):
        if self.year is None:
            return "not known"
        return "before 1960" if self.year < 1960 else f"{self.year // 10 * 10}s"


FIELDS = [f.name for f in fields(Song)]


def file_of(sid, data=DATA):
    """The song's Guitar Pro file, or None, whether the song has passed or not: for taking in and checking songs only."""
    return next((f for f in (data / f"{sid}{e}" for e in TABS) if f.exists()), None)


def tab_of(sid, data=DATA):
    """The Guitar Pro file of a song that has passed, or None when it isn't here. A part has none to give: `read_tab`."""
    if parts.is_part(sid):
        raise passes.NotAdmitted(f"{sid}: only its passages may be used, by catalog.read_tab")
    file = file_of(sid, data)
    return passes.same_file(sid, file, "tab") if file and data is DATA else file


def read_tab(sid):
    """The tab of a song that has passed, or None when it isn't here. Of a part only what was admitted: no note outside its
    passages, and no other guitar at all; `tab.spans` says which seconds those are."""
    from . import tabs
    if not parts.is_part(sid):
        file = tab_of(sid)
        return tabs.read(file) if file else None
    rows = parts.load()
    part = parts.demand([sid], "this script", rows)[sid]
    parts.same_file(sid, DATA / "parts" / f"{part.song}.guitars.json", "guide", rows)
    file = file_of(part.song, DATA / "parts")
    return tabs.only(tabs.read(parts.same_file(sid, file, "tab", rows)), part.track, part.spans) if file else None


def supplement():
    """The guitars that may teach by passages, each a Song of its own whose id is the part's (admission/parts.py)."""
    if not SUPPLEMENT.exists() or os.environ.get("LEADSHEET_SUPPLEMENT") == "off":
        return []
    from .admission import isolated
    known, benchmark = {s.id: s for s in listed(SUPPLEMENT)}, listed()
    out = [replace(known[p.song], id=p.id) for p in parts.parts().values()]
    if bad := [f"{s.id}: {why}" for s in out if (why := isolated.held_back(s, benchmark))]:
        raise passes.NotAdmitted("; ".join(bad))
    return sorted(out, key=lambda s: s.id)


def lessons():
    """Everything a model may learn from note by note or chord by chord: the train songs, and the passages of others. What
    needs a whole song (key, meter, tempo) learns from `train_songs` alone."""
    extra = supplement()
    if os.environ.get("LEADSHEET_SUPPLEMENT") == "train-artists":
        from .admission.isolated import who
        held = {who(s.artist) for s in load() if s.split != "train"}
        extra = [s for s in extra if who(s.artist) not in held]
    return train_songs() + extra


def load():
    """The songs, all of which have passed. Raises passes.NotAdmitted when one hasn't."""
    songs = listed()
    passes.demand([s.id for s in songs], "songs.csv")
    return songs


def listed(path=SONGS):
    """Every line of songs.csv, passed or not: for taking in and checking songs only."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"{path}: the columns must be {', '.join(FIELDS)}")
        return [Song(**{**r, "year": int(r["year"]) if r["year"] else None, "bpm": int(r["bpm"])}) for r in rows]


def waiting():
    """The songs that didn't pass, for `import` to take in again when a better file comes."""
    return listed(WAITING) if WAITING.exists() else []


def train_songs():
    """The songs that models may learn from: those of the train split whose own files are here."""
    return [s for s in load() if s.split == "train" and s.traits == "file"]


def learned(path=LEARNED):
    """{model: the ids of the songs it learned from}. A model that isn't in it is older than the split."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def demand(ids, whose):
    """Raises passes.NotAdmitted unless every song, and every part of one, has passed."""
    passes.demand([i for i in ids if not parts.is_part(i)], whose)
    parts.demand([i for i in ids if parts.is_part(i)], whose)


def keep_learned(model, songs, path=LEARNED):
    """Write down what a model of the app learned from. It belongs in the same commit as the model."""
    wrong = [s.id for s in songs if s.split != "train"]
    if wrong:
        raise ValueError(f"{model} learned from songs outside the train split: {', '.join(wrong)}")
    demand([s.id for s in songs], model)
    lines = [f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted({**learned(path), model: sorted(s.id for s in songs)}.items())]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def save(songs, path=SONGS):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(FIELDS)
        for s in songs:
            w.writerow(["" if getattr(s, k) is None else getattr(s, k) for k in FIELDS])


def problems(songs):
    """Everything wrong with the list, as sentences; an empty list when it is sound."""
    out, seen = [], set()
    allowed = {"genre": GENRES, "meter": METERS, "tuning": TUNINGS, "capo": ("yes", "no"),
               "split": SPLITS, "traits": TRAITS, "part": PARTS, "unscored": UNSCORED}
    for s in songs:
        if s.id in seen:
            out.append(f"{s.id}: listed twice")
        seen.add(s.id)
        if not re.fullmatch(r"[a-z0-9]+(-+[a-z0-9]+)*", s.id):
            out.append(f"{s.id}: an id has only a-z, 0-9 and dashes")
        out += [f"{s.id}: {k} can't be {getattr(s, k)!r}" for k, ok in allowed.items() if getattr(s, k) not in ok]
        if not re.fullmatch(r"[A-G][#b]? (major|minor)", s.key):
            out.append(f"{s.id}: key can't be {s.key!r}")
        if not 30 <= s.bpm <= 300:
            out.append(f"{s.id}: bpm can't be {s.bpm}")
        if s.year is not None and not 1900 <= s.year <= 2100:
            out.append(f"{s.id}: year can't be {s.year}")
        if not s.artist or not s.title:
            out.append(f"{s.id}: needs an artist and a title")
    splits = defaultdict(set)
    for s in songs:
        splits[s.artist].add(s.split)
    out += [f"{artist}: in both train and validation" for artist, of in splits.items() if {"train", "validation"} <= of]
    return out
