"""Small train-only three-outcome chooser. The labels describe matches, not proven sources."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import multiprocessing as mp
from time import perf_counter

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from benchmark import catalog, recordings, run, score, tabs
from benchmark.admission.isolated import who
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch
from models.common.folds import FOLDS, fold
from .replay import ROOT, others, panel
from .stems import clock, maps


def evidence(notes, net, band, alone):
    t, p = (np.array([n[k] for n in notes]) for k in ("start", "pitch"))
    columns = [p, [n["amp"] for n in notes], [n["end"] - n["start"] for n in notes]]
    for g, d in ((net, band), alone):
        columns.extend(chooser._by_itself(t, p, g, d))
        for source, rate in ((g, 100), (d, 50)):
            onset = source["onset"]
            if "onset2" in source:
                onset = np.maximum(onset, source["onset2"])
            at = np.rint(t * rate).astype(int)
            # The relative strength of the pitch and attack in this recording.
            power = np.mean(source["frame"] ** 2, axis=0)
            columns.extend([power[p - 21], power[p - 21] / max(power.max(), 1e-6)])
            for x in (source["frame"], onset):
                columns.extend(x[(at + round(dt * rate)).clip(0, len(x) - 1), p - 21]
                               for dt in (-.12, -.04, 0, .04, .12, .3))
    return np.column_stack(columns).astype(np.float32)


def example(job):
    song, source = job
    if song.split != "train" or not recordings.audio_of(song.id):
        raise ValueError("Whole admitted train recordings only")
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return None
    root = run.folder(song.id)
    cents = int((root / "cents.txt").read_text())
    sub = clock(root, cents)
    g = features.guitar_notes(sub / "guitar.wav", sub)["all"]
    d = features.whole_band(sub / "guitar.wav", sub)
    alone = maps(song, "sum") if source == "sum" else features.by_itself(sub / "alone.wav", sub)
    notes, _ = chooser.heard_by_all(g, d, None)
    scale = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    timed = [dict(n, start=n["start"] / scale) for n in notes]
    mask = run.taught(tab, fit, [n["start"] for n in timed])
    valid = [n for n, ok in zip(timed, mask) if ok]
    labels = {id(e): 1 for _, e in score.match(fit, others(tab), valid)}
    labels.update({id(e): 2 for _, e in score.match(fit, tabs.main_guitar(tab).notes, valid)})
    return fold(song.artist), evidence(notes, g, d, alone)[mask], np.array([labels.get(id(e), 0) for e in valid])


def fit(job):
    rows, exclude, seed = job
    x, y = zip(*[(x, y) for k, x, y in rows if k not in exclude])
    weight = np.concatenate([np.full(len(v), 1 / np.sqrt(len(v))) for v in y])
    tree = HistGradientBoostingClassifier(max_iter=80, learning_rate=.09, max_leaf_nodes=12, min_samples_leaf=60,
                                          max_features=.35, l2_regularization=5., early_stopping=False, random_state=seed)
    tree.fit(np.concatenate(x), np.concatenate(y), sample_weight=weight / weight.mean())
    if list(tree.classes_) != [0, 1, 2]:
        raise ValueError("Missing outcome")
    return tree


def train(rows, pool, seed, dest):
    import joblib
    folds = range(FOLDS)
    pairs = list(combinations(folds, 2))
    jobs = [(rows, pair, seed) for pair in pairs + [(k,) for k in folds]]
    inside = list(pool.map(fit, jobs))
    inner = dict(zip(pairs, inside[:len(pairs)]))
    for k, model in enumerate(inside[len(pairs):]):
        # Calibrate only on logits from trees excluding both this outer fold and the example.
        x, y = zip(*[(inner[tuple(sorted((k, j)))].decision_function(x), y) for j, x, y in rows if j != k])
        calibration = LogisticRegression(max_iter=300).fit(np.concatenate(x), np.concatenate(y))
        joblib.dump((model, calibration), dest / f"{k}.joblib")


def predict(kind, song, notes, net, band, alone):
    import joblib
    model, calibration = joblib.load(ROOT / kind / f"{fold(song.artist)}.joblib")
    x = evidence(notes, net, band, alone)
    return calibration.predict_proba(model.decision_function(x))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=["roles", "small", "sum-small"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    songs = catalog.train_songs() if args.kind == "roles" else panel()
    if len({who(s.artist) for s in songs}) != len({(who(s.artist), fold(s.artist)) for s in songs}):
        raise ValueError("Artist crosses folds")
    dest = ROOT / (args.kind + str(args.seed))
    dest.mkdir()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        start = perf_counter()
        rows = [r for r in pool.map(example, [(s, args.kind.split("-")[0]) for s in songs]) if r is not None]
        print(len(rows), "songs", np.bincount(np.concatenate([r[2] for r in rows])), "features", perf_counter() - start)
        start = perf_counter()
        train(rows, pool, args.seed, dest)
        print("fit", perf_counter() - start)
