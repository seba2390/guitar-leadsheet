"""Calibrate the string listeners on what the app actually transcribes.

First run benchmark.run on the same train recordings. No tab notes or tunings are fed to the engine.
python -m experiments.string_sound.transcribed --jobs 10 --runs fast48 even --export trial.pt
"""
import argparse
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from benchmark import catalog, recordings, run, score, tabs
from benchmark.admission import parts
from leadsheet.guitar import fingering, stringnet, tab
from leadsheet.guitar.tuning import Guitar
from leadsheet.sound import pitch, separate
from models.common.folds import FOLDS, fold, held_artist
from models.stringnet import data, songs, stretch, train, whole

CACHE = data.FOLDER / "transcribed"


def material(song, held=None):
    """Match the main part after transcribing. The engine's tuning, pitches and neighbours remain unchanged."""
    folder = CACHE if held is None else CACHE / f"fold{fold(held)}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{song.id}.npz"
    torch.set_num_threads(1)
    out = run.folder(song.id)
    track, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(track)
    if main is None or len(main.tuning) != 6 or tight < score.TIGHT:
        return
    models = run.unseen(held or song.artist)
    result = run.analyze(song.id, {**models, "clues": "strings", "string_model": "off", "cache_pictures": "1"})
    guitar = Guitar(tuple(result["meta"]["open"]), result["meta"]["capo"])
    found = result.get("heard", [])
    cents = result["meta"]["cents_off"]
    factor = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    if track.spans is not None:
        keep = songs.inside(track.spans, run.heard_when(song.id, fit), [n["start"] * factor for n in found])
        found = [n for n, ok in zip(found, keep) if ok]
    matches = {id(n): ref.string for ref, n in score.match(fit, main.notes, found)}
    if len(matches) < 20:
        return
    engine = fingering.string_costs(guitar.fretted(found), fingering.load(models["hand_model"]),
                                    [n["heard"] for n in found], guitar.strings)
    stem = out / "stems" / "htdemucs" / "mix" / separate.ALONE if factor == 1 else out / f"retuned{cents:+d}/alone.wav"
    sound, rate = sf.read(stem, dtype="float32", always_2d=True)
    if rate != stringnet.clips.RATE:
        raise ValueError(f"Unexpected sample rate {rate}")
    midi = np.array([n["pitch"] for n in found])
    start, end = (np.array([n[k] for n in found]) * factor for k in ("start", "end"))
    i = np.lexsort((midi, start))
    fret = midi[i, None] - guitar.open
    i = i[((fret >= 0) & (fret <= tab.MAX_FRET)).any(1)]
    if not len(i):
        return
    clips = stringnet.pictures(sound.mean(1), start[i], end[i], midi[i])
    np.savez(path, **clips, start=start[i], end=end[i], pitch=midi[i], opens=guitar.open, engine=engine[i],
             string=[matches.get(id(found[j]), -1) for j in i], conf=[found[j].get("conf", 1.) for j in i],
             standard=tuple(main.tuning) == tabs.STANDARD and not main.capo, tuned=guitar.open == score.opens(main))
    if held is not None and fold(song.artist) == fold(held):
        link = CACHE / f"{song.id}.part"
        link.hardlink_to(path)
        link.replace(CACHE / path.name)


def learnable(d):
    """A matched note whose tab string the detected tuning can play. No guessed labels."""
    y = d["string"]
    fret = d["pitch"] - d["opens"][y.clip(min=0)]
    return (y >= 0) & (fret >= 0) & (fret <= tab.MAX_FRET)


def views(job):
    song, runs = job
    torch.set_num_threads(1)
    with np.load(CACHE / f"{song.id}.npz") as f:
        d = {k: f[k] for k in f.files}
    x = stringnet.inputs(d)

    def predict(name):
        weights = train.RUNS / name / f"fold{data.fold(song.artist)}.pt"
        net = stringnet.like(torch.load(weights, map_location="cpu", weights_only=True)).eval()
        return stringnet.says(net, x, np.arange(len(d["pitch"])))

    plain, *answers = map(predict, ["habit", *runs])
    with np.load(stretch.USUAL) as f:
        fits, sharp = stretch.fits(d, np.exp(answers[0]), f["usual"])
    features = stringnet.views(d, answers, plain, dict(fits=fits, sharp=sharp))
    return (*features, np.where(learnable(d), d["string"], -1))


def evaluate(job):
    song, said = job
    with np.load(CACHE / f"{song}.npz") as f:
        d = {k: f[k] for k in ("start", "end", "pitch", "opens", "engine", "string", "conf", "standard", "tuned")}
    out = []
    for share in (0., .3, .5, .7, 1.):
        costs = (1 - share) * np.minimum(d["engine"], 60) - share * np.maximum(said, -60)
        found = whole.strings(d, costs)
        match = d["string"] >= 0
        out.append((found[match] == d["string"][match]).mean() * 100)
    return bool(d["standard"]), bool(d["tuned"]), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--prepare", action="store_true", help="prepare just the completed songs in the current benchmark cache")
    parser.add_argument("--gpu", action="store_true", help="the engine's networks on the graphics card")
    args = parser.parse_args()
    if not args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    CACHE.mkdir(parents=True, exist_ok=True)
    links, known = recordings.links(), whole.known()
    songs = [s for s in catalog.lessons() if parts.is_part(s.id) or links.get(s.id, {}).get("confidence") == "confirmed"]
    if args.prepare:
        songs = [s for s in songs if list(run.folder(s.id).rglob("feat_chords.npz"))]
    else:
        songs = [s for s in songs if s.id in known]
        if len(songs) != len(known) or not songs:
            raise ValueError("Check the confirmed train set")
    with get_context("spawn").Pool(args.jobs, run._start, (get_context("spawn").Semaphore(1),)) as pool:
        if args.prepare:
            for k in range(FOLDS):
                artist = held_artist(songs, k)
                pool.starmap(material, [(s, artist) for s in songs], chunksize=1)
                print(f"fold {k}: {len(songs)} transcriptions checked", flush=True)
            return
        pool.map(material, songs, chunksize=1)
        songs = [s for s in songs if (CACHE / f"{s.id}.npz").exists()]
        artists = {s.id: s.artist for s in songs}
        seen = dict(zip(artists, pool.map(views, [(s, args.runs) for s in songs], chunksize=1)))
        print(f"{len(songs)} songs, {sum((z[3] >= 0).sum() for z in seen.values())} playable matches", flush=True)
        said = {}
        for part in pool.map(whole.weigh, [(k, seed, seen, artists, 1500) for seed in range(2) for k in range(data.FOLDS)], chunksize=1):
            for s, x in part.items():
                said[s] = said.get(s, 0) + x / 2
        scores = pool.map(evaluate, list(said.items()))
        print("On matched notes before dropping strays, shares 0, .3, .5, .7, 1")
        for group in ("all", "standard", "tuned", "wrong tuning"):
            rows = [r for standard, tuned, r in scores if {"all": True, "standard": standard, "tuned": tuned, "wrong tuning": not tuned}[group]]
            if rows:
                print(group, len(rows), np.round(np.mean(rows, 0), 2))
        if args.export:
            whole.export(args.export, ["habit", *args.runs], seen, artists, pool)


if __name__ == "__main__":
    main()
