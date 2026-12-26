"""Finish a fresh fit after voicing, tuningnet.songs, spectra and synthetic practice.

Run only in a new training workspace with no earlier weights or transcriptions.
python -m experiments.clean.listeners
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from benchmark import catalog, recordings, run, score
from models.common.folds import FOLDS
from models.stringnet import data, train
from models.tuningnet import ear, practice, songs, spectra

LOGS = catalog.DATA / "clean-logs"


def step(name, module, *args):
    start = time.monotonic()
    log = LOGS / name
    command = [sys.executable, "-u", "-m", module, *map(str, args)]
    print("Starting", name, flush=True)
    with log.open("w") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    text = log.read_text()
    if result.returncode or "!!" in text:
        raise RuntimeError(f"{name} failed, see {log}\n{text[-1500:]}")
    print(f"{name} finished in {time.monotonic() - start:.0f}s", flush=True)


def folds(name, module, *args):
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(step, f"{name}-{k}", module, *args, "--fold", k) for k in range(FOLDS)]
        for task in tasks:
            task.result()


def check_inputs():
    train = catalog.train_songs()
    if not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA training machine")
    if not practice.FILE.is_file() or not catalog.learned().get("shape_model"):
        raise ValueError("Finish synthetic practice and voicing first")
    expected = {s.id for s in train if run.lined_up(s.id)[2] >= score.TIGHT}
    for folder in [songs.HEARD, spectra.FOLDER, *(songs.HEARD / f"fold{k}" for k in range(FOLDS))]:
        if {p.stem for p in folder.glob("*.npz")} != expected:
            raise ValueError(f"Expected all {len(expected)} aligned train songs in {folder}")
    for s in train:
        if not recordings.audio_of(s.id) or not catalog.tab_of(s.id):
            raise FileNotFoundError(s.id)
        for key, file in run.unseen(s.artist).items():
            if key not in ("string_model", "tuning_ear") and not file.is_file():
                raise FileNotFoundError(file)
    print(f"{len(train)} train songs, {len(expected)} aligned", flush=True)


def tuning():
    folds("low", "models.tuningnet.lownet", "train")
    step("low-score", "models.tuningnet.lownet", "score")
    folds("ear", "models.tuningnet.ear", "blindlong:steps=5000,blind=1,drop=.5,smooth=.1,fresh=1")
    folds("judge", "models.tuningnet.train", "big2", "--ear", "blindlong", "--size", 256, 5,
          "--steps", 5000, "--batch", 32, "--real", 4, "--drop", .15)
    step("judge-score", "models.tuningnet.train", "big2", "--score")
    step("tuning-save", "models.tuningnet.save", "big2")


def strings(band=False, jobs=10):
    step("stretch", "models.stringnet.stretch")
    train = "models.stringnet.train"
    step("first", train, "first", "--first", "--share", "guitarset=.3", "made=.7", "--steps", 8000,
         "--batch", 512, "--gpu", "--fast", "--why", "Clean shared start without songs")
    step("habit", train, "habit", "--deaf", "--from", "nothing", "--gpu", "--why", "Clean pitch-only control")
    share = ("--share", "songs=.45", "band=.25", "guitarset=.1", "made=.2") if band else ()
    step("fast48", train, "fast48", "--from", "nothing", *share, "--batch", 512, "--gpu", "--fast", "--why", "Clean listener from scratch")
    step("even", train, "even", "--evenly", *share, "--batch", 512, "--gpu", "--fast", "--why", "Clean listener with equal string sampling")
    step("before", "models.stringnet.reader", "before", "--steps", 12000, "--pace", .0004)
    found = "models.stringnet.found"
    step("bands", found, "bands")
    step("transcribed", "experiments.string_sound.transcribed", "--prepare", "--runs", "fast48", "even", "--jobs", jobs, "--gpu")
    step("hear", found, "hear", "--jobs", 16)
    args = ("found1", "--steps", 3000, "--own", 1000)
    folds("reader", found, *args, "--workers", 6)
    step("reader-all", found, *args, "--all")
    step("strings-save", found, "found1", "--save")


def benchmark(tag="clean", jobs=10, *options):
    eligible = [s for s in catalog.load() if s.split in ("train", "validation")]
    for s in eligible:
        models = run.models(s)
        if s.split == "validation" and models:
            raise ValueError("Validation must use the app bundle")
        for path in models.values():
            if not path.is_file():
                raise FileNotFoundError(path)
    path = run.RESULTS / f"{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    step(f"benchmark-{tag}", "benchmark.run", "--jobs", jobs, "--tag", tag, "--opt", "cache_pictures=1", *options)
    results = json.loads(path.read_text())["songs"]
    if set(results) != {s.id for s in eligible} or not all(
            d["scores"] and np.isfinite(list(d["scores"].values())).all() for d in results.values()):
        raise ValueError("Incomplete benchmark results")
    print(f"Scored {len(results)} train and validation songs", flush=True)


if __name__ == "__main__":
    for path in (data.FOLDER / "transcribed", train.RUNS, ear.RUNS):
        if path.exists():
            raise FileExistsError(f"Use a fresh training workspace: {path}")
    check_inputs()
    LOGS.mkdir()
    tuning()
    strings()
    benchmark()
