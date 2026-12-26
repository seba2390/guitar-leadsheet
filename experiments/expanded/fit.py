"""Fit in a fresh workspace with checked features, filtered SynthTab and rebuilt practice (see README)."""
import argparse
import os

import torch

from benchmark import catalog, recordings, run
from benchmark.admission.isolated import who
from experiments.clean import listeners, prepare
from experiments.clean.listeners import step
from models.stringnet import data


def check_lessons():
    held = {who(s.artist) for s in catalog.load() if s.split != "train"}
    lessons = catalog.lessons()
    if os.environ.get("LEADSHEET_SUPPLEMENT") != "train-artists" or any(who(s.artist) in held for s in lessons):
        raise ValueError("Reserve validation and test artists throughout this fit")
    for s in lessons:
        folder = run.folder(s.id)
        if not recordings.audio_of(s.id) or not catalog.read_tab(s.id):
            raise FileNotFoundError(s.id)
        if not (folder / "timing.npz").is_file() or not list(folder.rglob("feat_chords.npz")):
            raise ValueError(f"Incomplete benchmark preparation: {s.id}")
    print(f"Checked {len(lessons)} lessons", flush=True)


def clips():
    if catalog.learned() or not listeners.practice.FILE.is_file():
        raise ValueError("Start without fitted weights and with fresh synthetic tuning practice")
    prepare.prepare_stems()
    step("clips", "models.stringnet.songs", "songs", "--jobs", 10)
    labels = data.load("songs")[1]
    print(f'{len(labels["song"])} clips from {len(set(labels["song"]))} lessons', flush=True)


def both(name):
    step(name, f"models.{name}.train", "--jobs", 5)
    step(f"{name}-app", f"models.{name}.train", "--jobs", 5, "--save")


def base():
    step("notes", "models.notes.train", "--jobs", 6, "--save")
    both("chords")
    both("key")
    step("finder", "models.tuning.train", "--net", "--save", "--jobs", 6)
    step("fingering", "models.fingering.train", "--save", "--at-once", 2, "--jobs", 5)
    step("shapes", "models.shapes.train", "--jobs", 10)
    both("voicing")
    step("tempo", "models.tempo.train", data.FOLDER / "guitarset", "--save")


def tuning():
    ids = listeners.LOGS / "train.txt"
    ids.write_text("".join(s.id + "\n" for s in catalog.train_songs()))
    step("tuning-inputs", "models.tuningnet.songs", ids, "--jobs", 12)
    step("spectra", "models.tuningnet.spectra", "--jobs", 12)
    listeners.check_inputs()
    listeners.tuning()


def strings():
    if not (data.FOLDER / "band.npz").is_file():
        raise FileNotFoundError("Finish and pack the fresh band practice first")
    listeners.strings(band=True, jobs=4)


def measure():
    learned = catalog.learned()
    expected = set(run.unseen(catalog.train_songs()[0].artist)) | {"shape_net", "tempo_choice"}
    if learned.keys() != expected or set().union(*learned.values()) - {s.id for s in catalog.lessons()}:
        raise ValueError("Incomplete model ledger or a source outside this fit")
    listeners.benchmark("expanded92", 4)
    listeners.benchmark("finder92", 4, "--opt", "tuning_ear=off")
    listeners.benchmark("oracle92", 4, "--opt", "tuning=tab")


if __name__ == "__main__":
    stages = (clips, base, tuning, strings, measure)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", nargs="+", choices=[stage.__name__ for stage in stages])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA training machine")
    check_lessons()
    listeners.LOGS.mkdir(exist_ok=True)
    for stage in stages:
        if stage.__name__ in args.stages:
            stage()
