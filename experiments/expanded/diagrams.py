"""Train-only screen: can the final transcription choose better diagrams from the shape network's beam?"""
import argparse
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score
from experiments.clean import paired
from leadsheet.guitar import shapenet


def support(result, shapes):
    """Reward matching both the pitches and their strings, counting a held note more than a passing one."""
    notes = result["notes"]
    start, end, pitch, string = (np.array([n[k] for n in notes]) for k in ("start", "end", "pitch", "string"))
    pitches = shapes + np.array(result["open"])
    on = shapes >= 0
    count = on.sum(2)
    by_pitch, by_string = np.zeros(count.shape), np.zeros(count.shape)
    for i, (a, b, _) in enumerate(result["shapes"]):
        duration = np.minimum(end, b) - np.maximum(start, a)
        selected = duration > .05
        coverage = np.zeros((6, 128))
        np.add.at(coverage, (string[selected], pitch[selected]), duration[selected])
        coverage = np.minimum(coverage / max(.1 * (b - a), .05), 1)
        match = coverage[np.arange(6), pitches[i]] * on[i]
        by_string[i] = 2 * match.sum(1) / np.maximum(1, count[i] + coverage.sum())
        # Do not credit a pitch twice for a unison.
        seen = np.zeros((len(shapes[i]), 128), bool)
        rows, cols = np.nonzero(on[i])
        seen[rows, pitches[i, rows, cols]] = True
        heard = coverage.max(0)
        by_pitch[i] = 2 * (seen @ heard) / np.maximum(1, seen.sum(1) + heard.sum())
    return by_pitch, by_string


def measure(song):
    import torch
    torch.set_num_threads(1)
    tab, fit, _ = run.lined_up(song.id)
    beams = []
    original = shapenet.likely

    def capture(*args):
        out = original(*args)
        beams.append(out)
        return out

    with patch.object(shapenet, "likely", capture):
        options = {k: str(p) for k, p in run.models(song).items()}
        result = score.view(run.analyze(song.id, {**options, "cache_pictures": "1", "nn_device": "cpu"}))
    baseline = score.voicings(tab, fit, result)
    if len(beams) != 1:
        raise ValueError(f"Expected a single shape beam for {song.id}")
    held, chance = beams[0]
    pitch, strings = support(result, held)
    variants = {"original": baseline}
    for name, votes in (("beam alone", 0), ("pitch", pitch), ("strings", strings), ("both", (strings + pitch) / 2)):
        ranking = np.where((held >= 0).sum(2) >= 3, chance + 8 * votes, -np.inf)
        shapes = []
        for (a, b, old), candidates, row in zip(result["shapes"], held, ranking):
            chosen = [int(f) if f >= 0 else None for f in candidates[row.argmax()]] if np.isfinite(row).any() else old
            shapes.append((a, b, chosen))
        variants[name] = score.voicings(tab, fit, {**result, "shapes": shapes})
    return variants


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    reference = paired.read(args.tag, {s.id: s for s in catalog.load() if s.split in ("train", "validation")})
    train = [s for s in catalog.train_songs() if "shape" in reference[s.id]]
    spawn = get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(1),)) as pool:
        rows = pool.map(measure, train, chunksize=1)
    for metric in ("shape", "voicing", "voicing_notes"):
        which = [i for i, s in enumerate(train) if metric in reference[s.id]]
        print(metric, len(which), flush=True)
        for name in rows[0]:
            values = np.array([rows[i][name][metric] for i in which]) * 100
            delta = values - np.array([reference[train[i].id][metric] for i in which]) * 100
            print(f"  {name}: {values.mean():.2f}, change {delta.mean():+.2f}, SD {delta.std(ddof=1):.2f}")
