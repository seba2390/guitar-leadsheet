"""Everything that hears the guitar, learned again from Stem Fission's stems: `voc` for the band, `chain` for the guitar alone, its bass
and other for what lies low (see replay.py). In a fresh workspace whose runs hold these stems in place of Demucs' and no features of
the old ones. Chord shapes, the tempo of solo guitars and all practice from tabs or computed sounds hear no separated guitar: kept.

python -m experiments.fission.full stems SEPARATED_RUNS     # in the new workspace: the stems, from the folder `separate.py` wrote to
python -m experiments.fission.full hear | base | listeners | reader | measure"""
import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmark import catalog, run
from benchmark.admission import parts
from experiments.clean import listeners, prepare
from experiments.expanded.fit import check_lessons
from experiments.neck.rebuild import step
from models.stringnet import data

RUNS, FOUND, WHY = ("fissionfast", "fissioneven"), "models.stringnet.found", "Hears the guitar in Stem Fission's stems"


def stems(source):
    from leadsheet.sound import separate
    from scipy.signal import resample_poly
    from .replay import guitar_of, read, write
    wanted = {parts.song_of(s.id) for s in catalog.lessons()} | {s.id for s in catalog.load() if s.split == "validation"}
    for sid in sorted(wanted):
        into, new, root = run.RUNS / sid / "stems/htdemucs/mix", source / sid / "fission/small", source / sid
        if (into / "ready").exists():
            continue
        shutil.rmtree(into, ignore_errors=True)
        into.mkdir(parents=True)
        write(into / "no_vocals.wav", read(root / "mix.wav") - read(new / "vocals.wav"))
        shutil.copyfile(guitar_of(new, "chain", root), into / separate.ALONE)
        low = np.stack([read(new / f"{x}.wav").mean(1) for x in ("other", "bass")])
        write(into / separate.LOW, resample_poly(low, 1, 44100 // separate.LOW_RATE, axis=1).T.astype(np.float32), separate.LOW_RATE)
        (into / "ready").touch()
    print(len(wanted), "songs", flush=True)


def hear():
    step("heard", "benchmark.run", "--jobs", 4, "--tag", "newstems")
    # Not `benchmark.run --passages`: it also asks for the songs of validation and test artists, which this fit leaves out.
    songs = {parts.song_of(s.id): s for s in catalog.lessons() if parts.is_part(s.id)}
    spawn = get_context("spawn")
    with spawn.Pool(4, run._start, (spawn.Semaphore(3),)) as pool:
        said = pool.map(run.listen, songs.values(), chunksize=1)
    if failed := [x for x in said if x.startswith("!!")]:
        raise RuntimeError("\n".join(failed))
    print(len(said), "passage songs heard", flush=True)


def base():
    step("notes", "models.notes.train", "--jobs", 6, "--save")
    for name in ("chords", "key"):
        step(name, f"models.{name}.train", "--jobs", 5)
        step(f"{name}-app", f"models.{name}.train", "--jobs", 5, "--save")
    step("finder", "models.tuning.train", "--save", "--jobs", 6)
    step("fingering", "models.fingering.train", "--save", "--at-once", 2, "--jobs", 5)
    step("voicing", "models.voicing.train", "--jobs", 6)
    step("voicing-app", "models.voicing.train", "--jobs", 6, "--save")
    step("profiles", "models.tuningnet.profiles")


def listen():
    if not (listeners.LOGS / "clips.done").exists():
        shutil.rmtree(data.FOLDER / "stems", ignore_errors=True)
        prepare.prepare_stems()
    step("clips", "models.stringnet.songs", "songs", "--jobs", 10)
    for name, options in zip(RUNS, [("--from", "nothing"), ("--evenly",)]):
        step(name, "models.stringnet.train", name, *options, "--batch", 512, "--gpu", "--fast", "--why", WHY)


def reader():
    step("transcribed", "experiments.string_sound.transcribed", "--prepare", "--runs", *RUNS, "--jobs", 6, "--gpu")
    step("hear", FOUND, "hear", "--runs", *RUNS, "--jobs", 10)
    args = ("fissionreader", "--runs", *RUNS, "--before", "cleanbefore", "--steps", 3000, "--own", 1000)
    with ThreadPoolExecutor(3) as pool:
        for task in [pool.submit(step, f"reader-{k}", FOUND, *args, "--fold", k, "--workers", 6) for k in range(data.FOLDS)]:
            task.result()
    step("all", FOUND, *args, "--all")
    step("save", FOUND, "fissionreader", "--runs", *RUNS, "--save")


def measure():
    listeners.benchmark("fission", 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("stems", "hear", "base", "listeners", "reader", "measure"))
    parser.add_argument("source", type=Path, nargs="?")
    a = parser.parse_args()
    listeners.LOGS.mkdir(exist_ok=True)
    if a.stage == "stems":
        stems(a.source)
    else:
        check_lessons() if a.stage != "hear" else None
        {"hear": hear, "base": base, "listeners": listen, "reader": reader, "measure": measure}[a.stage]()
