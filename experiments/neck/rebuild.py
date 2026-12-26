"""Dependent fits, after rebuilding fingering and shapes. One fresh workspace per fit.

Run with the expanded disk guard. The two stages may be resumed independently.
Do not reuse the completion markers after changing inputs, code or weights.
"""
import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from experiments.clean import listeners
from experiments.expanded.fit import check_lessons
from models.stringnet import data
from .strict import check

RUNS = ("cleanfast", "cleaneven")
FOUND = "models.stringnet.found"


def available():
    user = os.environ.get("CHECK_USER")
    if user and subprocess.run(["pgrep", "-u", user], stdout=subprocess.DEVNULL).returncode != 1:
        raise RuntimeError("Training machine in use")
    subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv"], check=True)
    subprocess.run(["free", "-g"], check=True)
    subprocess.run(["df", "-h", "."], check=True)


def step(name, *args):
    done = listeners.LOGS / f"{name}.done"
    if not done.exists():
        available()
        start = time.monotonic()
        listeners.step(name, *args)
        done.write_text(f"{time.monotonic()-start:.1f} seconds\n")


def inputs():
    step("finder", "models.tuning.train", "--net", "--save", "--jobs", 8)
    step("voicing", "models.voicing.train", "--jobs", 10)
    step("voicing-app", "models.voicing.train", "--jobs", 10, "--save")
    step("profiles", "models.tuningnet.profiles")
    for run, options in zip(RUNS, [("--from", "nothing"), ("--evenly",)]):
        step(run, "models.stringnet.train", run, *options, "--batch", 512, "--gpu", "--fast",
             "--why", "Leave out the band examples made with the earlier tab archive")
    step("before", "models.stringnet.reader", "cleanbefore", "--steps", 12000, "--pace", .0004)
    step("bands", FOUND, "bands")


def reader():
    if not all((listeners.LOGS / f"{s}.done").exists() for s in ("finder", "bands")):
        raise ValueError("Complete the inputs first")
    step("transcribed", "experiments.string_sound.transcribed", "--prepare", "--runs", *RUNS, "--jobs", 8, "--gpu")
    step("hear", FOUND, "hear", "--runs", *RUNS, "--jobs", 10)
    args = ("neckreader", "--runs", *RUNS, "--before", "cleanbefore", "--steps", 3000, "--own", 1000)
    with ThreadPoolExecutor(3) as pool:
        tasks = [pool.submit(step, f"reader-{k}", FOUND, *args, "--fold", k, "--workers", 6)
                 for k in range(data.FOLDS)]
        for task in tasks:
            task.result()
    step("all", FOUND, *args, "--all")
    step("save", FOUND, "neckreader", "--runs", *RUNS, "--save")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inputs", "reader"))
    args = parser.parse_args()
    check()
    check_lessons()
    listeners.LOGS.mkdir(exist_ok=True)
    (inputs if args.stage == "inputs" else reader)()
