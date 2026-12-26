"""Learn when a guitar recorded alone is counted at half or double the beat tracker's tempo (leadsheet/rhythm/meter.py).

    python -m models.tempo.train GUITARSET            check, by player and artist
    python -m models.tempo.train GUITARSET --save     learn from all of it and write leadsheet/data/tempo_choice.json

GUITARSET has a folder for each recording, with audio.wav and truth.json. The train songs count as well: they say how slow
songs are counted. The engine only follows the choice when nothing was separated, so no score of the benchmark depends on it.
"""
import argparse
import json
import multiprocessing
import tempfile
from pathlib import Path

import numpy as np

from benchmark import catalog
from leadsheet.rhythm import meter
from ..common.folds import fold

NEAR, SONG, CALM = 0.04, 4.0, 1.0  # how far off a tempo may be; what a song weighs beside a recording of 30 seconds
PLAIN = {"chord_names": "rules", "tuning_ear": "off", "string_model": "off", "notes": "merged", "tuning": "standard", "capo": "0", "fretnet": "off"}


def grids(analyze, tempo):
    """[(what is known of a beat grid, whether its tempo is right)]: the tracker's first, then half and double it."""
    seen, real = [], (meter.tempo_model, meter.grid_score)
    meter.tempo_model = lambda: {"ratios": meter.TEMPO_RATIOS}
    meter.grid_score = lambda _, x: -float(len(seen.append(x) or seen))  # each lower than the one before: the first stays
    try:
        analyze()
    finally:
        meter.tempo_model, meter.grid_score = real
    return [(x, abs(120 * 2 ** x[0] - tempo) <= NEAR * tempo) for x in seen]


def look(job):
    """(who plays, whether it is a song, its grids)."""
    from benchmark import run
    from leadsheet import engine
    if isinstance(job, catalog.Song):
        return f"fold {fold(job.artist)}", True, grids(lambda: run.analyze(job.id, dict(PLAIN)), job.bpm)
    wav = job / "audio.wav"
    with tempfile.TemporaryDirectory() as out:
        return job.name[:2], False, grids(lambda: engine.analyze_audio(wav, wav, Path(out), job.name, dict(PLAIN), progress=lambda *_: None),
                                          json.loads((job / "truth.json").read_text())["tempo"])


def learn(some):
    """The weights by which the right one of a recording's grids comes out highest (logistic regression)."""
    from scipy.optimize import minimize
    x, y = (np.array([g[k] for _, _, of in some for g in of], float) for k in (0, 1))
    w = np.array([SONG if song else 1.0 for _, song, of in some for _ in of])
    w *= np.where(y > 0, 0.5 / max((w * y).sum(), 1e-9), 0.5 / max((w * (1 - y)).sum(), 1e-9)) * len(y)
    mean, size = x.mean(0), x.std(0) + 1e-6
    z = np.c_[(x - mean) / size, np.ones(len(x))]

    def loss(b):
        s = z @ b
        gap = w * (1 / (1 + np.exp(-s)) - y)
        return (w * (np.logaddexp(0, s) - y * s)).sum() + 0.5 / CALM * b[:-1] @ b[:-1], z.T @ gap + np.r_[b[:-1], 0] / CALM

    b = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    return {"mu": mean.tolist(), "sd": size.tolist(), "coef": b[:-1].tolist(), "intercept": float(b[-1]), "ratios": list(meter.TEMPO_RATIOS)}


def right(some, model=None):
    """How often the tempo is right: the tracker's, or the one the model picks."""
    return np.mean([of[int(np.argmax([meter.grid_score(model, x) for x, _ in of])) if model else 0][1] for _, _, of in some])


def main():
    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("guitarset", type=Path)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    songs = [s for s in catalog.train_songs() if (run.folder(s.id) / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        found = [r for r in pool.map(look, [*sorted(args.guitarset.glob("*_comp")), *songs], chunksize=1) if r[2]]
    for who in ("recorded alone", "songs"):
        of = [r for r in found if r[1] == (who == "songs")]
        held = [right([r for r in of if r[0] == p], learn([r for r in found if r[0] != p])) * sum(r[0] == p for r in of) for p in {r[0] for r in of}]
        print(f"{who}: tempo right {100 * right(of):.1f}% by the tracker, {100 * sum(held) / len(of):.1f}% chosen, by weights that never saw who plays ({len(of)})")
    if args.save:
        meter.TEMPO_MODEL.write_text(json.dumps(learn(found), indent=1) + "\n")
        catalog.keep_learned("tempo_choice", songs)
        print("wrote", meter.TEMPO_MODEL)


if __name__ == "__main__":
    main()
