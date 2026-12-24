"""Train the app's note chooser (leadsheet/notechooser.py): which of the notes heard would a transcriber write?

    python -m benchmark.train_notes            five-fold check, by artist: how good are the notes chosen?
    python -m benchmark.train_notes --save     learn from all of the songs and write leadsheet/data/notes.npz

A note is right when anyone but the singer plays it in the tab. It learns from every song twice, with and
without MuScriptor's notes, so that one model serves both. Run it after benchmark.run has heard the songs;
validation and test songs are never opened.
"""
import argparse
import multiprocessing
import re

import numpy as np

from leadsheet import notechooser

from . import catalog, score, tabs
from .train_fingering import FOLDS, fold

OTHERS = 0.5  # what a note that only another player plays counts, against one of the main guitar's


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that never learned from this artist."""
    return data / f"notes-fold{fold(artist)}.npz"


def look(song):
    """(the artist's fold, with MuScriptor?, clues, played by anyone?, by the main guitar?, how many notes that
    has) for the song with and without MuScriptor; nothing if its tab can't tell."""
    from . import run
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or not main.notes:
        return []
    played = [n for t in tab.tracks if any(t.tuning) and not re.search(score.VOICE, t.name, re.I) for n in t.notes]
    out = []
    for second in ("on", "off"):
        seen, real = [], notechooser.choose
        notechooser.choose = lambda *heard, **_: seen.append(heard) or []
        try:
            run.analyze(song.id, {"key": "rules", "second": second, "hand_model": "none", "voicing": "library"})
        finally:
            notechooser.choose = real
        net, heard, others, beats, places, *_ = seen[0]
        when = run.heard_when(song.id, fit)
        if second == "on" and not others:
            continue
        notes, band = notechooser.heard_by_all(net, heard, others)
        x = notechooser.clues(notes, net, heard, others, band, beats, places)
        inside = np.array([when(0.0) - 0.1 <= n["start"] <= when(tab.duration) for n in notes])
        index = {id(n): i for i, n in enumerate(notes)}
        marks = []
        for of in (played, main.notes):
            hit = np.zeros(len(notes), bool)
            hit[[index[id(n)] for _, n in score.match(when, of, notes)]] = True
            marks.append(hit[inside])
        out.append((fold(song.artist), second == "on", x[inside], *marks, len(main.notes)))
    return out


def learn(songs):
    from sklearn.ensemble import HistGradientBoostingClassifier
    x, right = np.concatenate([s[2] for s in songs]), np.concatenate([s[3] | s[4] for s in songs])
    weight = np.concatenate([np.where(s[3] & ~s[4], OTHERS, 1.0) / np.sqrt(len(s[2])) for s in songs])
    trees = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=80,
                                           max_features=0.15, l2_regularization=5.0, early_stopping=False, random_state=0)
    return notechooser.packed(trees.fit(x, right, weight / weight.mean()))


def f_score(song, p, keep):
    _, _, _, anyone, own, total = song
    chosen = p > keep
    right, found = anyone[chosen].mean() if chosen.any() else 0.0, own[chosen].sum() / total
    return 2 * right * found / (right + found) if right + found else 0.0


def check(job):
    k, songs = job
    model = learn([s for s in songs if s[0] != k])
    np.savez_compressed(catalog.DATA / f"notes-fold{k}.npz", **model)  # for scoring the engine without having seen the artist
    return [(s, notechooser.chances(s[2], model)) for s in songs if s[0] == k]


def _look(song):
    try:
        return look(song)
    except Exception as e:  # one song's missing file must not cost the others
        print(f"!! {song.id}: {e!r}"[:200], flush=True)
        return []


def main():
    from . import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    songs = [s for s in catalog.train_songs() if (run.RUNS / s.id / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        found = sum(pool.map(_look, songs, chunksize=1), [])
    print(f"{len(found)} songs, with and without MuScriptor, {sum(len(s[2]) for s in found)} notes heard", flush=True)
    if args.save:
        np.savez_compressed(notechooser.WEIGHTS, **learn(found))
        catalog.keep_learned("note_model", songs)
        return print("wrote", notechooser.WEIGHTS)
    with spawn.Pool(FOLDS) as pool:
        done = sum(pool.map(check, [(k, found) for k in range(FOLDS)], chunksize=1), [])
    for keep in (0.24, 0.28, 0.32, 0.36, 0.4):
        with_, without = (100 * np.mean([f_score(s, p, keep) for s, p in done if s[1] == on]) for on in (True, False))
        print(f"artists not learned from, notes over {keep:.2f}: F {with_:.1f}% with MuScriptor, {without:.1f}% without")


if __name__ == "__main__":
    main()
