"""Train the app's note chooser (leadsheet/notes/notechooser.py): which of the notes heard would a transcriber write?

    python -m models.notes.train            five-fold check, by artist: how good are the notes chosen?
    python -m models.notes.train --save     learn from all of the songs and write leadsheet/data/notes.npz

A note is right when anyone but the singer plays it in the tab. There are two sets of
trees, for songs with and without MuScriptor's notes, and each looks twice: the second look knows what the first
made of the other notes. Plainer ones do without the guitar by itself, for a recording that wasn't separated and for
the tuning finder. Run it after benchmark.run has heard the songs; validation and test songs are never opened.
"""
import argparse
from itertools import combinations
import multiprocessing
import re
from types import SimpleNamespace

import numpy as np

from benchmark import catalog, score, tabs
from leadsheet.notes import notechooser
from ..common.folds import FOLDS, fold

OTHERS = 0.5  # what a note that only another player plays counts, against one of the main guitar's


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that never learned from this artist."""
    return data / f"notes-fold{fold(artist)}.npz"


def look(song):
    """What there is to learn from the song, with and without MuScriptor: the clues of every note heard, and which of them
    are played by anyone and by the main guitar; nothing if its tab can't tell."""
    from benchmark import run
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
            run.analyze(song.id, {"key": "rules", "tuning_ear": "off", "second": second, "fretnet": "off",
                                  "tuning": "standard", "capo": "0", "chord_names": "rules", "tempo_choice": "off"})
        finally:
            notechooser.choose = real
        net, heard, others, beats, places, alone, *_ = seen[0]
        when = run.heard_when(song.id, fit)
        if second == "on" and not others:
            continue
        notes, band = notechooser.heard_by_all(net, heard, others)
        inside = np.array([when(0.0) - 0.1 <= n["start"] <= when(tab.duration) for n in notes])
        index, marks = {id(n): i for i, n in enumerate(notes)}, np.zeros((2, len(notes)), bool)
        for hit, of in zip(marks, (played, main.notes)):
            hit[[index[id(n)] for _, n in score.match(when, of, notes)]] = True
        out.append(SimpleNamespace(
            fold=fold(song.artist), plain=notechooser.clues(notes, net, heard, others, band, beats, places).shape[1], second=second == "on", x=notechooser.clues(notes, net, heard, others, band, beats, places, alone),
            notes=[{k: n[k] for k in ("start", "pitch")} for n in notes], beats=np.asarray(beats), places=np.asarray(places),
            inside=inside, anyone=marks[0], own=marks[1], total=len(main.notes)))
    return out


def learn(rows, songs):
    """Trees that tell the notes that are played, from each song's `rows` of clues."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    x, right = np.concatenate([r[s.inside] for r, s in zip(rows, songs)]), np.concatenate([(s.anyone | s.own)[s.inside] for s in songs])
    weight = np.concatenate([(np.where(s.anyone & ~s.own, OTHERS, 1.0) / np.sqrt(s.inside.sum()))[s.inside] for s in songs])
    trees = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=80,
                                           max_features=0.15, l2_regularization=5.0, early_stopping=False, random_state=0)
    return notechooser.packed(trees.fit(x, right, weight / weight.mean()))


def _learn(job):
    return learn(*job)


def f_score(song, p, keep):
    chosen = (p > keep) & song.inside
    right, found = song.anyone[chosen].mean() if chosen.any() else 0.0, song.own[chosen].sum() / song.total
    return 2 * right * found / (right + found) if right + found else 0.0


def second_rows(song, p):
    return np.hstack([song.x, notechooser.again(song.notes, p, song.beats, song.places)])


def teach(found, pool):
    """(for each fold the trees that never saw its artists, and last those that saw all; [(song, first look, second look)])"""
    others = [[s for s in found if s.fold != k] for k in range(FOLDS)] + [found]
    first = pool.map(_learn, [([s.x for s in songs], songs) for songs in others], chunksize=1)
    # For the app, leave out the example's fold. For a fold model, also leave out
    # the artist being scored, even from the trees making its training features.
    looks = [notechooser.chances(s.x, first[s.fold]) for s in found]
    rows = [second_rows(s, p) for s, p in zip(found, looks)]
    pairs = list(combinations(range(FOLDS), 2))
    subsets = [[s for s in found if s.fold not in pair] for pair in pairs]
    inner = dict(zip(pairs, pool.map(_learn, [([s.x for s in group], group) for group in subsets], chunksize=1)))
    jobs = []
    for k, songs in enumerate(others[:-1]):
        features = [second_rows(s, notechooser.chances(s.x, inner[min(k, s.fold), max(k, s.fold)])) for s in songs]
        jobs.append((features, songs))
    again = pool.map(_learn, jobs + [(rows, found)], chunksize=1)
    models = [{**a, **{notechooser.SECOND + k: v for k, v in b.items()}} for a, b in zip(first, again)]
    return models, [(s, p, notechooser.chances(r, again[s.fold])) for s, p, r in zip(found, looks, rows)]


def main():
    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    songs = [s for s in catalog.train_songs() if (run.RUNS / s.id / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        examples = pool.map(look, songs, chunksize=1)
    songs = [s for s, rows in zip(songs, examples) if rows]
    found = sum(examples, [])
    if not found:
        raise ValueError("no song to learn from")
    # with MuScriptor there are more notes to choose from, and more to know of each: other trees
    models = [{} for _ in range(FOLDS + 1)]
    with spawn.Pool(FOLDS + 1) as pool:
        for kind, name in (("", "without MuScriptor"), (notechooser.WITH, "with MuScriptor")):
            some = [s for s in found if s.second == bool(kind)]
            if not some:
                if not kind:
                    raise ValueError("Missing training examples without MuScriptor")
                print(f"no song's notes {name}, omitting those trees", flush=True)
                continue
            print(f"{name}: {len(some)} songs, {sum(len(s.notes) for s in some)} notes heard", flush=True)
            made, done = teach(some, pool)
            models = [{**m, **{kind + k: v for k, v in new.items()}} for m, new in zip(models, made)]
            for keep in (0.24, 0.28, 0.32):
                one, two = (100 * np.mean([f_score(s, look[i], keep) for s, *look in done]) for i in range(2))
                print(f"artists not learned from, notes over {keep:.2f}: F {one:.1f}% at the first look, {two:.1f}% at the second", flush=True)
        plain = pool.map(_learn, [([s.x[:, :s.plain] for s in found if s.fold != k], [s for s in found if s.fold != k])
                                  for k in range(FOLDS + 1)], chunksize=1)  # no fold is number FOLDS: these learn from all
    models = [{**m, **{notechooser.PLAIN + k: v for k, v in new.items()}} for m, new in zip(models, plain)]
    for k in range(FOLDS):  # for scoring the engine without having seen the artist
        np.savez_compressed(catalog.DATA / f"notes-fold{k}.npz", **models[k])
    if args.save:
        np.savez_compressed(notechooser.WEIGHTS, **models[FOLDS])
        catalog.keep_learned("note_model", songs)
        print("wrote", notechooser.WEIGHTS)


if __name__ == "__main__":
    main()
