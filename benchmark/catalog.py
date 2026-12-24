"""songs.csv: one line per song. The only definition of what is in the benchmark."""
import csv
import json
import re
from collections import defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
SONGS = HERE / "songs.csv"
LEARNED = HERE / "learned.json"  # which songs each of the app's models learned from, since there is a train split
DATA = HERE / "data"  # the tab, .json and audio of each song; local, never committed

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
    id: str           # artist-title, as in the link: jeff-buckley-hallelujah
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
    traits: str       # "estimate": meter to capo are from memory. "file": read from the song's .gp
    unscored: str = ""  # what its files don't say for sure: "key", "chords", "key chords" or ""
    part: str = "even"  # "even": picked to spread every trait. "extra": more songs, mostly to learn from.
                      # "tuned": picked because their tuning is rare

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


def tab_of(sid, data=DATA):
    """The song's Guitar Pro file, or None."""
    return next((f for f in (data / f"{sid}{e}" for e in TABS) if f.exists()), None)


def load(path=SONGS):
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != FIELDS:
            raise ValueError(f"{path}: the columns must be {', '.join(FIELDS)}")
        return [Song(**{**r, "year": int(r["year"]) if r["year"] else None, "bpm": int(r["bpm"])}) for r in rows]


def train_songs():
    """The songs that models may learn from: those of the train split whose own files are here."""
    return [s for s in load() if s.split == "train" and s.traits == "file"]


def learned(path=LEARNED):
    """{model: the ids of the songs it learned from}. A model that isn't in it is older than the split."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def keep_learned(model, songs, path=LEARNED):
    """Write down what a model of the app learned from. It belongs in the same commit as the model."""
    wrong = [s.id for s in songs if s.split != "train"]
    if wrong:
        raise ValueError(f"{model} learned from songs outside the train split: {', '.join(wrong)}")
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
