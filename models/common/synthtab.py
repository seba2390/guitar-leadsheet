"""Thousands of guitar tabs to practise on, from SynthTab (Zang et al., 2024), as if a listener had written them down.

    python -m models.common.synthtab all_jams.zip     read its tabs into benchmark/data/synthtab.pkl

The tabs of the train songs are too few to learn how guitarists play. SynthTab has the tabs of some 20,000
songs (https://synthtab.dev, "tablature" in JAMS format, CC BY-NC 4.0). They have no recordings of real bands.
What the engine would hear is made up: notes go missing, other players' and false ones come in, and each gets
a simulated confidence (`Heard`), independent of the benchmark artists.
Songs that are on the benchmark's list are left out, whoever's version it is.
"""
import json
import pickle
import re
import sys
import unicodedata
import zipfile
from multiprocessing import Pool

import numpy as np

from benchmark import catalog
from leadsheet.guitar.fingering import FRETS
from leadsheet.guitar.tuning import Guitar

FILE = catalog.DATA / "synthtab.pkl"
TICKS = 960                             # to a quarter note
FEWEST = 30, 100                        # notes that a track, and a guitar to learn from, must have
WRONG = (-12, 12, 7, -5, 3, -2, 2, 5, -7, 4, 0, 24, 19)  # semitones a listener's false notes lie from true ones


# ---- reading the collection

def plain(title):
    """A title without brackets, accents and punctuation."""
    title = re.sub(r"[(\[].*?[)\]]", "", title.replace("_", ""))
    return re.sub(r"[^a-z0-9]+", "", unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower())


def on_our_list():
    """{plain title: the words of each artist's name} of the benchmark's songs, and of those that teach by passages."""
    out = {}
    for s in [*catalog.load(), *catalog.supplement()]:
        out.setdefault(plain(s.title), []).append({plain(w) for w in s.artist.split()} - {"the", "and", "of", "a", ""})
    return out


def is_listed(name, songs):
    """Whether "Artist - Title" is on the benchmark's list, a number or more words after the title or not."""
    artist, *parts = name.split(" - ")
    words = {plain(w) for w in re.split(r"[\s,]+", artist)}
    for k in range(len(parts)):
        title = plain(" - ".join(parts[k:]))
        alike = {title, re.sub(r"\d+$", "", title), *(t for t in songs if len(t) > 5 and t in title)}
        if any(who & words for t in alike for who in songs.get(t, ())):
            return True
    return False


def track(jam):
    """(General MIDI program, open strings, rows of start, end, string, fret) of one JAMS file, None without notes.
    Its times are ticks; string 0 is the lowest."""
    opens, rows, tempo = {}, [], []
    for part in jam["annotations"]:
        if part["namespace"] == "note_tab":
            string = part["sandbox"]["string_index"]
            opens[string] = part["sandbox"]["open_tuning"]
            rows += [(n["time"], n["time"] + n["duration"], string, n["value"]["fret"]) for n in part["data"]]
        elif part["namespace"] == "tempo":
            tempo += [(t["time"], t["value"]) for t in part["data"]]
    if len(rows) < FEWEST[0] or not tempo:
        return None
    rows, (when, bpm) = np.array(sorted(rows), float), np.array(sorted(tempo), float).T
    a_tick = 60 / TICKS / bpm.clip(20, 400)
    at = np.r_[0, np.cumsum(np.diff(when) * a_tick[:-1])]
    for k in (0, 1):
        i = np.searchsorted(when, rows[:, k], "right").clip(1) - 1
        rows[:, k] = at[i] + (rows[:, k] - when[i]) * a_tick[i]
    rows[:, 2] = len(opens) - rows[:, 2]
    return jam["sandbox"]["instrument"], tuple(opens[s] for s in range(len(opens), 0, -1)), rows


def song(tracks):
    """(guitars, basses) as `train_fingering.parts` gives them: of a guitar its notes (start, string, pitch where it
    would sound in standard tuning, length), how far it is from that, and its strings; of a bass only the notes."""
    guitars, basses = [], []
    for program, opens, rows in tracks:
        start, end, string, fret = rows.T
        if program in range(24, 32) and len(opens) == 6:
            guitar, ok = Guitar(opens), (fret <= FRETS) & (end - start > 0.02)
            notes = np.unique(np.c_[start, string, np.array(guitar.strings)[string.astype(int)] + fret, end - start][ok], axis=0)
            if len(notes) >= FEWEST[1]:
                guitars.append((notes.astype(np.float32), guitar.by, guitar.strings))
        elif len(opens) in (4, 5):
            notes = np.unique(np.c_[start, np.full(len(rows), -1), np.array(opens)[string.astype(int)] + fret, end - start], axis=0)
            basses.append(notes.astype(np.float32))
    return guitars, basses


def _read(job):
    path, songs = job
    out = []
    with zipfile.ZipFile(path) as z:
        for name, files in songs:
            tracks = []
            for f in files:
                try:
                    tracks.append(track(json.loads(z.read(f))))
                except (KeyError, IndexError, ValueError):  # a few files are broken
                    pass
            guitars, basses = song([t for t in tracks if t])
            if guitars:
                out.append((name, guitars, basses))
    return out


def read(path, jobs=10):
    """Every song in the zip that isn't on our list: [(name, guitars, basses)]."""
    ours, by_song = on_our_list(), {}
    for f in zipfile.ZipFile(path).namelist():
        if m := re.match(r"outall/(.*) - gp\w__\d+ - .*__midi/.*\.jams$", f):
            by_song.setdefault(m[1], []).append(f)
    keep = sorted((n, f) for n, f in by_song.items() if not is_listed(n, ours))
    print(f"{len(by_song)} songs, {len(by_song) - len(keep)} of them on our list and left out", flush=True)
    with Pool(jobs) as pool:
        return sum(pool.imap(_read, [(path, keep[i:i + 300]) for i in range(0, len(keep), 300)]), [])


def songs():
    if not FILE.exists():
        raise SystemExit(f"{FILE.name} is missing: download SynthTab's tablature and run python -m models.common.synthtab")
    with open(FILE, "rb") as f:
        return pickle.load(f)


# ---- as if heard

def confidences():
    """Overlapping confidence ranges for guitar, accompaniment and false notes.

    Shared pretraining cannot borrow even confidence histograms from held-out artists.
    """
    rng = np.random.default_rng(0)
    return [[0.08 + 0.92 * rng.beta(a, b, 256) for a, b in ((3, 2), (2, 3), (1, 5))]]


class Heard:
    """What a listener makes of a guitar, others playing along."""

    def __init__(self):
        self.sure = confidences()

    def __call__(self, rng, song, k, start, end, lost=0.5, false=2.0, more=()):
        """Rows of start, end, pitch, chance, string (-1: not this guitar's note) between two times: guitar `k` of
        `song`, up to `lost` of its notes missing, the others, `more` rows like theirs (start, -1, pitch, length), and
        up to `false` wrong notes for every right one. Pitches are where the guitar would sound in standard tuning."""
        _, guitars, basses, *_ = song
        notes, by, _ = guitars[k]
        chances = self.sure[rng.integers(len(self.sure))]
        during = lambda rows: rows[(rows[:, 0] >= start) & (rows[:, 0] < end)]
        some = lambda rows, missing: rows[rng.random(len(rows)) >= missing]
        own = during(notes)
        missing = np.clip(rng.uniform(0.03, max(lost, 0.03)) + rng.normal(0, 0.25 * min(2 * lost, 1), 128), 0, 0.97)  # some pitches fare worse
        own = some(own, missing[own[:, 2].astype(int).clip(0, 127)])
        rest = [np.zeros((0, 4)), *more]
        for j, (theirs, moved, _) in enumerate(guitars):
            if j != k and rng.random() < 0.6:
                rest.append(some(during(theirs), rng.uniform(0.1, 0.8)) + (0, 0, moved - by, 0))
        for theirs in basses[:2]:
            rest.append(some(during(theirs), rng.uniform(0.3, 0.95)) + (0, 0, 12 * (rng.random() < 0.3) - by, 0))
        others = np.concatenate(rest)
        real = np.concatenate([own, others])
        wrong = real[rng.integers(max(len(real), 1), size=int(len(real) * rng.uniform(0, false)))]
        wrong = np.c_[wrong[:, 0] + rng.normal(0, 0.3, len(wrong)), wrong[:, 1], wrong[:, 2] + rng.choice(WRONG, len(wrong)),
                      wrong[:, 3] * rng.uniform(0.2, 1, len(wrong))]
        out = []
        for who, (rows, sure) in enumerate(zip((own, others, wrong), chances)):
            out.append(np.c_[rows[:, 0], rows[:, 0] + rows[:, 3] * rng.uniform(0.4, 1.1, len(rows)), rows[:, 2],
                             rng.choice(sure, len(rows)), rows[:, 1] if who == 0 else np.full(len(rows), -1)])
        return np.concatenate(out)


def picker(songs, size):
    """A function that draws a song; `size` says how much there is in one. Long ones come up more, but not in proportion."""
    odds = np.cumsum(np.sqrt([size(s) for s in songs]))
    return lambda rng: songs[min(np.searchsorted(odds / odds[-1], rng.random()), len(songs) - 1)]


def main():
    found = read(sys.argv[1])
    with open(FILE, "wb") as f:
        pickle.dump(found, f, protocol=4)
    print(f"{len(found)} songs with {sum(len(s[1]) for s in found)} guitars, wrote {FILE.name}")


if __name__ == "__main__":
    main()
