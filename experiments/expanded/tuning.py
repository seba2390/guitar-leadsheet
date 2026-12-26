"""Screen tuning clues on train, then check the stronger prior through the full engine on train and validation."""
import argparse
import json
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score, tabs
from experiments.clean import paired
from leadsheet.guitar import tuningnet


def clues(rows, heard):
    """Score recurring low notes, ringing open strings and first-position shapes without fitting any weights."""
    start, end, pitch, confidence = rows.T
    pitch = pitch.astype(int)
    weight = confidence ** 2 * np.clip(heard["rel"], 0, 1) * np.clip(heard["rise"] / 6, 0, 1)
    weight *= np.clip((end - start) / .2, 0, 1)
    # Count a repeated riff less than support across several sections.
    counts = np.zeros((int(start.max() // 10) + 1, 128))
    np.add.at(counts, ((start // 10).astype(int), pitch), weight)
    support = np.minimum(counts, 1).sum(0)
    opens = tuningnet.WAYS
    bass = opens[:, 0]
    below = np.cumsum(support)[bass - 1]
    low = np.log1p(support[bass]) - np.log1p(below)
    sustain = np.bincount(pitch, weight * np.clip(end - start, 0, 1), minlength=128)
    ringing = np.log1p(sustain[opens]).mean(1)
    # Common open C, A, G, E, D, Am, Em and Dm shapes, low to high. -1 mutes a string.
    shapes = np.array([[-1, 3, 2, 0, 1, 0], [-1, 0, 2, 2, 2, 0], [3, 2, 0, 0, 0, 3],
                       [0, 2, 2, 1, 0, 0], [-1, -1, 0, 2, 3, 2], [-1, 0, 2, 2, 1, 0],
                       [0, 2, 2, 0, 0, 0], [-1, -1, 0, 2, 3, 1]])
    windows = np.zeros((int(start.max() * 2) + 1, 128))
    np.maximum.at(windows, ((start * 2).astype(int), pitch), weight)
    observed = windows[windows.sum(1) >= 1]
    positions = opens[:, None, :] + shapes
    common = np.zeros(len(opens))
    if len(observed):
        for i, p in enumerate(positions):
            matched = (observed[:, p] * (shapes >= 0)).sum(2)
            common[i] = (matched.max(1) / observed.sum(1)).mean()
    return {"bass": low, "ring": ringing, "shapes": common}


def listen(song):
    import torch
    torch.set_num_threads(1)
    judge = tuningnet.judge
    evidence = {}

    def capture(rows, low, heard, x, faster, base, trained, where):
        evidence.update(finder=tuningnet.finder(base), **clues(rows, heard))
        evidence["full"] = judge(rows, low, heard, x, faster, base, trained, where)
        return evidence["full"]

    with patch.object(tuningnet, "judge", capture):
        _, result, error = run.one((song, {"cache_pictures": "1", "nn_device": "cpu"}))
    if error:
        raise RuntimeError(error)
    if not evidence:
        raise ValueError(f"Listener not called for {song.id}")
    truth = score.opens(tabs.main_guitar(catalog.read_tab(song.id)))
    correct = (tuningnet.WAYS == truth).all(1)
    if correct[evidence["full"].argmax()] != result["scores"]["tuning"]:
        raise ValueError(f"Tuning disagrees with engine on {song.id}")
    return correct, evidence


def report(rows):
    correct = np.stack([c for c, _ in rows])
    known = correct.any(1)
    print(f"{len(rows)} train, {known.sum()} in candidate set, {correct[:, :tuningnet.KNOWN].any(1).sum()} in finder")
    scores = {k: np.stack([d[k] for _, d in rows]) for k in rows[0][1]}
    full, finder = scores["full"], scores["finder"]
    original = correct[np.arange(len(rows)), full.argmax(1)]
    trials = {"full": full, "finder": finder, "half listener": (full + finder) / 2,
              "stronger prior": full + tuningnet.USUAL, "weaker prior": full - .5 * tuningnet.USUAL}
    for name in ("bass", "ring", "shapes"):
        cue = scores[name]
        trials[name] = full + (cue - cue.mean(1, keepdims=True)) / np.maximum(cue.std(1, keepdims=True), 1e-6)
    for name, values in trials.items():
        order = np.argsort(-values, axis=1)
        hits = np.take_along_axis(correct & np.isfinite(values), order, axis=1)
        right = hits[:, 0]
        print(f"{name:18} top 1/2/3: {right.sum()}/{hits[:, :2].sum()}/{hits[:, :3].sum()} "
              f"+{(right & ~original).sum()} -{(~right & original).sum()}")
    return original


def stronger(song):
    judge = tuningnet.judge

    def prefer_common(*args):
        return judge(*args) + tuningnet.USUAL

    with patch.object(tuningnet, "judge", prefer_common):
        sid, result, error = run.one((song, {"cache_pictures": "1", "nn_device": "cpu"}))
    if error:
        raise RuntimeError(error)
    return sid, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--prior-tag", help="score the stronger tuning prior instead of screening train clues")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    songs = {s.id: s for s in catalog.load() if s.split in ("train", "validation")}
    baseline = paired.read(args.tag, songs)
    spawn = get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(1),)) as pool:
        if args.prior_tag:
            results = dict(pool.map(stronger, songs.values(), chunksize=1))
            scores = {i: row["scores"] for i, row in results.items()}
            if scores.keys() != songs.keys() or any(not v or not np.isfinite(list(v.values())).all() for v in scores.values()):
                raise ValueError("Incomplete stronger-prior benchmark")
            paired.report(baseline, scores, songs)
            with (run.RESULTS / f"{args.prior_tag}.json").open("x") as f:
                json.dump({"options": {"extra_log_prior": 1, "nn_device": "cpu"}, "songs": results}, f)
        else:
            train = catalog.train_songs()
            rows = pool.map(listen, train, chunksize=1)
            np.testing.assert_array_equal(report(rows), [baseline[s.id]["tuning"] for s in train])
