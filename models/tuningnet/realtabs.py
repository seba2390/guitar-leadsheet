"""Guitar parts from real tabs in every tuning, to practise on: SynthTab only has standard tuning and drop D, and what is written
anew for the others is not what a guitarist would play there. Two sources: the tabs of our train songs, and a local folder of tabs
in altered tunings whose recordings we don't have. No artist of a validation or test song is let in.

python -m models.tuningnet.realtabs FOLDER"""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from benchmark import catalog, tabs
from leadsheet.guitar.tuning import STANDARD
from ..common.folds import fold
from ..common.synthtab import plain
from ..stringnet import data

FILE = data.FOLDER / "tuning-realtabs.pkl"
FRETS, FEWEST = 24, 150


def parts(path):
    """(guitars, basses) as `synthtab.song` gives them, but pitches as they sound and a guitar's own open strings: a guitar is
    (rows of start, string, pitch, length; 0; open strings, capo included)."""
    guitars, basses = [], []
    for t in tabs.read(path).tracks:
        if not t.notes or not any(t.tuning):
            continue
        rows = lambda string: np.array(sorted({(n.start, string(n), n.midi, n.end - n.start) for n in t.notes if n.fret <= FRETS and n.end - n.start > .02}), np.float32)
        if len(t.tuning) == 6 and len(t.notes) >= FEWEST and t.program in range(24, 32) and min(t.tuning) > 27:
            opens = tuple(int(p + t.capo) for p in t.tuning)
            guitars.append((rows(lambda n: n.string), 0, opens))
        elif len(t.tuning) in (4, 5):
            basses.append(rows(lambda n: -1))
    guitars, basses = [g for g in guitars if len(g[0]) >= FEWEST], [b for b in basses if len(b)]
    return guitars, basses


def main():
    others = {plain(s.artist) for s in catalog.load() if s.split != "train"}
    train = [(s.artist, catalog.tab_of(s.id)) for s in catalog.train_songs() if s.traits == "file"]
    listed = {(plain(s.artist), plain(s.title)) for s in catalog.load()}
    for folder in sorted(Path(sys.argv[1]).glob("*/*")):
        if folder.is_dir() and " - " in folder.name:
            artist, title = folder.name.split(" - ", 1)
            if plain(artist) in others or (plain(artist), plain(title)) in listed:
                continue
            train += [(artist, f) for f in sorted(folder.iterdir()) if f.suffix in (".gp", ".gpx", ".gp5", ".gp4", ".gp3")][:1]
    out, bad = [], 0
    for artist, path in train:
        try:
            guitars, basses = parts(path)
        except Exception as e:
            bad += 1
            print("!!", repr(e)[:100])
            continue
        if guitars:
            out.append((fold(artist), guitars, basses))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(pickle.dumps(out, 4))
    kinds = Counter()
    for _, guitars, _ in out:
        for _, _, opens in guitars:
            steps = np.subtract(opens, STANDARD)
            kinds[tuple(int(x) for x in steps - round(float(np.median(steps))))] += 1
    print(f"{len(train)} tabs, {bad} unreadable, {len(out)} with a guitar, {sum(kinds.values())} guitars; tunings but for how high: {kinds.most_common(25)}")


if __name__ == "__main__":
    main()
