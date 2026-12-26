"""Train-only replay with diagram placement before hand tracking and final TAB."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from time import perf_counter

import numpy as np

from benchmark import catalog, score
from experiments.attacks import replay

ROOT = catalog.DATA / "attribution"


def details(ref, est, fit):
    pairs = score.match(fit, ref, est)
    out = dict(main_p=len(pairs) / max(1, len(est)), main_r=len(pairs) / len(ref),
               main_f=2 * len(pairs) / (len(ref) + len(est)))
    for high in (False, True):
        group = [(r, e) for r, e in pairs if (r.fret >= 9) == high]
        if len(group) >= 20:
            out["high" if high else "low"] = float(np.mean([
                (r.string, r.fret) == (e["string"], e["fret"]) for r, e in group]))
    return out


def measure(job):
    song, modes, deterministic = job
    if deterministic:
        import torch
        torch.use_deterministic_algorithms(True)
    return replay.measure((song, modes), current=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("modes", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--deterministic", action="store_true", help="also export CUBLAS_WORKSPACE_CONFIG=:4096:8")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    songs = catalog.train_songs() if args.all else replay.panel()
    modes = ["base", *args.modes]
    ROOT.mkdir(exist_ok=True)
    start = perf_counter()
    if args.profile:
        songs = songs[:1]
        rows = dict([measure((songs[0], modes, args.deterministic))])
    else:
        with ProcessPoolExecutor(args.jobs, mp_context=mp.get_context("spawn")) as pool:
            rows = dict(pool.map(measure, [(s, modes, args.deterministic) for s in songs]))
    with (ROOT / f"{args.tag}.json").open("x") as f:
        json.dump(rows, f)
    print("wall", round(perf_counter() - start, 2))
    replay.report(rows, songs, modes)
