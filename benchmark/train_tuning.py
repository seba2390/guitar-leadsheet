"""Count what the app's tuning finder (leadsheet/tuningfinder.py) goes by, in the tuning songs.

    python -m benchmark.train_tuning            five-fold check, by artist: how often is the tuning right?
    python -m benchmark.train_tuning --save     count in all of them and write leadsheet/data/tuning.json

Run it after benchmark.run has heard the songs; held-out songs are never opened.
"""
import argparse
import json
import multiprocessing

import numpy as np

from leadsheet import tuning, tuningfinder as finder

from . import catalog, score, tabs
from .train_fingering import FOLDS, fold

CALM = 0.5  # keeps the weights small: there are few songs
# what is expected before any song is counted, worth a few songs: guitars in standard tuning come first,
# then those half a step down, and capos up to the fifth fret; a lowest note is mostly an open string
COMMON = np.outer([0.85, 0.12], [.01, .02, .04, .08, .2, .4, .03, .08, .06, .03, .03, .01, .01]).ravel()
LOW = np.array([.3, .2, .3, .5, .8, 6, 1, 1.5, 1.5, 1, 1, .8, .5, 1.5])
SPREAD = np.array([4] + [1] * 12 + [5])  # how many pitches the first and last columns stand for
STYLE = np.array([[1, 1, 3], [1, 1, 1], [3, 1, 1], [1, 1, 3]]) * 1.3


def unseen(artist, data=catalog.DATA):
    """The tables of the five-fold check that this artist wasn't counted in."""
    return data / f"tuning-fold{fold(artist)}.json"


def look(song):
    """(the artist's fold, the clues, the place of the tab's tuning; -1: none of the finder's, what the open
    strings sound), or None if the tab has no guitar or nothing told guitar from bass."""
    from . import run
    main = tabs.main_guitar(tabs.read(catalog.tab_of(song.id)))
    if main is None or not main.notes:
        return None
    seen, real = [], finder.find
    finder.find = lambda second, segments, _=None: seen.append((second, segments)) or tuning.Guitar()
    try:
        run.analyze(song.id, {"key": "rules", "hand_model": "none", "voicing": "library", "notes": "merged"})
    finally:
        finder.find = real
    if not seen[0][0]:
        return None
    opens = [g.open for _, _, g in finder.GUITARS]
    return (fold(song.artist), finder.clues(*seen[0]), opens.index(score.opens(main)) if score.opens(main) in opens else -1,
            score.opens(main))


def count(songs):
    """The tables, as logs of how often."""
    log = lambda x: np.log(x / x.sum())
    common, chords, style = 25 * COMMON / COMMON.sum(), np.full((12, 2), 0.01), STYLE.copy()
    low, bass = np.tile(0.7 * LOW, (len(finder.SHARES), 1)), 0.7 * LOW
    for _, song, at, _ in songs:
        common[at] += 1
        chords += np.roll(song["chords"], -finder.BY[at], 0) / len(songs)
        for k, p in enumerate(song["lowest"]):
            if p is not None:
                low[k, finder.away(p)[at]] += 1
        if song["bass"] is not None:
            bass[finder.away(song["bass"], finder.BASS)[at]] += 1
        if song["style"] is not None:
            style[finder.STYLE[at], song["style"]] += 1
    return {"common": log(common), "lowest": np.stack([np.log(x / x.sum() / SPREAD) for x in low]), "chords": log(chords),
            "style": np.log(style / style.sum(1, keepdims=True)), "bass": np.log(bass / bass.sum() / SPREAD)}


def learn(songs):
    """The tables, and a weight for each: learned from songs whose artist the tables were counted without."""
    from scipy.optimize import minimize
    songs = [s for s in songs if s[2] >= 0]
    x = np.stack([finder.terms(s[1], count([o for o in songs if o[0] != s[0]])) for s in songs])
    y, size = np.array([s[2] for s in songs]), x.reshape(-1, x.shape[2]).std(0) + 1e-6
    x = x / size

    def loss(w):
        s = x @ w
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        gap = p.copy()
        gap[np.arange(len(y)), y] -= 1
        return -np.log(p[np.arange(len(y)), y] + 1e-300).sum() + CALM * w @ w, np.einsum("sk,skc->c", gap, x) + 2 * CALM * w

    return {**count(songs), "weights": minimize(loss, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B").x / size}


def write(file, tables):
    file.write_text(json.dumps({k: np.round(v, 4).tolist() for k, v in tables.items()}) + "\n")


def _look(song):
    try:
        return look(song)
    except Exception as e:  # one song's missing file must not cost the others
        print(f"!! {song.id}: {e!r}"[:200], flush=True)


def main():
    from . import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    songs = [s for s in catalog.load() if s.split == "tuning" and s.traits == "file" and (run.RUNS / s.id / "feat_key.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        songs = [s for s in pool.map(_look, songs, chunksize=1) if s]
    if args.save:
        write(finder.WEIGHTS, learn(songs))
        return print(f"learned from {len(songs)} songs, wrote", finder.WEIGHTS)
    right, strings, usual = [], [], []
    for k in range(FOLDS):
        file = catalog.DATA / f"tuning-fold{k}.json"  # for scoring the engine without having seen the artist
        write(file, learn([s for s in songs if s[0] != k]))
        tables = {n: np.array(v) for n, v in json.loads(file.read_text()).items()}
        for _, song, _, opens in (s for s in songs if s[0] == k):
            p = finder.chances(song, tables)
            got = finder.GUITARS[int(p.argmax())][2].open if p.max() > finder.SURE else tuning.STANDARD
            right.append(got == opens)
            strings.append(np.mean(np.array(got) == opens[-6:]))
            usual.append((opens == tuning.STANDARD, np.mean(np.array(tuning.STANDARD) == opens[-6:])))
    a, b = np.mean(usual, 0)
    print(f"artists not learned from, {len(songs)} songs: tuning right {100 * np.mean(right):.1f}% (always standard {100 * a:.1f}%), "
          f"strings right {100 * np.mean(strings):.1f}% ({100 * b:.1f}%)")


if __name__ == "__main__":
    main()
