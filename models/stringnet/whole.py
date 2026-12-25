"""Whole songs: every note of the main guitar, clear or not, on the string the network and the engine agree on.

python -m models.stringnet.whole notes                    # the notes of each train song and what the engine makes of them
python -m models.stringnet.whole hear RUN                 # what a run says of them, by the fold that never heard the artist
python -m models.stringnet.whole weigh NAME --runs RUN ... --habit RUN     # weighed together, put through the engine, scored

The notes are as in the tab, so what is measured is the choice of the string and nothing else. Of songs in standard tuning
or any other. All in data/whole/."""
import argparse
import os
import pickle
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmark import catalog, tabs
from leadsheet.guitar import stringnet
from ..fingering.train import unseen
from . import data, songs, stretch, train

FOLDER = data.FOLDER / "whole"
HIGHEST = songs.HIGHEST
SHARES = (0.5, 0.7, 1.0)  # of the network in the final choice, against the engine
CLIPS = stringnet.CLIPS


def read(song, what):
    with np.load(FOLDER / f"{song}.{what}.npz") as f:
        return {k: f[k] for k in f.files}


def known():
    """The songs whose notes are there: {id: artist}."""
    return {s.id: s.artist for s in catalog.train_songs() if (FOLDER / f"{s.id}.notes.npz").exists()}


def notes(song):
    """The clips of the main guitar's notes, their strings in the tab and what each string costs by the engine's network."""
    import soundfile as sf
    import torch
    from leadsheet.guitar import fingering
    from leadsheet.guitar.tuning import Guitar
    path = FOLDER / f"{song.id}.notes.npz"
    lined_up = songs.STEMS / f"{song.id}.pkl"
    if path.exists() or not lined_up.exists():
        return
    torch.set_num_threads(1)
    times = pickle.loads(lined_up.read_bytes())
    main = tabs.main_guitar(tabs.read(catalog.tab_of(song.id)))
    if times["score"] < songs.FITS or times["tight"] < songs.TIGHT or main is None or len(main.tuning) != 6:
        return
    guitar = Guitar(tuple(p + main.capo for p in main.tuning), main.capo)
    opens = np.array(guitar.open)
    rows = np.array(sorted({(n.start, n.string, opens[n.string] + n.fret, n.end) for n in main.notes if n.fret <= HIGHEST}))
    if len(rows) < 20:
        return
    beat, string, pitch, stop = rows[:, 0], rows[:, 1].astype(int), rows[:, 2].astype(int), rows[:, 3]
    start, end = (np.interp(x, times["tab"], times["audio"]) for x in (beat, stop))
    engine = fingering.string_costs([{"start": a, "end": b, "pitch": int(p - guitar.by)} for a, b, p in zip(beat, stop, pitch)],
                                    fingering.load(unseen(song.artist)), strings=guitar.strings)
    sound, _ = sf.read(songs.STEMS / f"{song.id}.flac", dtype="float32")
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(path, start=beat, end=stop, pitch=pitch, string=string, opens=opens, engine=engine,
             **stringnet.pictures(sound, start, end, pitch))


def hear(job):
    song, artist, run = job
    import torch
    from . import model
    torch.set_num_threads(1)
    path, of = FOLDER / f"{song}.{run}.npy", train.RUNS / run
    weights = of / "net.pt" if (of / "net.pt").exists() else of / f"fold{data.fold(artist)}.pt"
    if path.exists():
        return
    d, state = read(song, "notes"), torch.load(weights)
    net = model.like(state)
    x = stringnet.inputs(d)
    np.save(path, model.says(net.eval(), x, np.arange(len(d["pitch"]))))


def guess(song, run):
    """(a song's notes, how likely the run finds each string)"""
    return read(song, "notes"), np.exp(np.load(FOLDER / f"{song}.{run}.npy"))


def measure(job):
    """How well the stretch of each note's overtones fits each string, the run's answers being the first guess."""
    song, run = job
    path = FOLDER / f"{song}.{run}.stretch.npz"
    if not path.exists():
        with np.load(stretch.USUAL) as f:
            fits, sharp = stretch.fits(*guess(song, run), f["usual"])
        np.savez(path, fits=fits, sharp=sharp)


def views(job):
    """What is known of a song's notes: (a row for each string of each note, a row for each note, strings that can play it,
    the tab's string)."""
    song, runs, habit = job
    d = read(song, "notes")
    answers = [np.load(FOLDER / f"{song}.{run}.npy") for run in runs]
    plain = np.load(FOLDER / f"{song}.{habit}.npy")
    return (*stringnet.views(d, answers, plain, read(song, f"{runs[0]}.stretch")), d["string"])


def weigh(job):
    """A small network that weighs it all, learned from the other artists' songs: {song: rows x 6 logarithms}."""
    fold, seed, seen, artists, steps = job
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    learn, rest = ([s for s in seen if (data.fold(artists[s]) != fold) == other] for other in (True, False))
    if fold is not None and not rest:
        return {}
    x, about, can, string = (torch.from_numpy(np.concatenate([seen[s][j] for s in learn])) for j in range(4))
    weight = torch.from_numpy(np.concatenate([np.full(len(seen[s][3]), len(seen[s][3]) ** -0.7) for s in learn]))

    # Transcribed songs retain unmatched neighbours for context. Only matched notes teach.
    weight[string < 0] = 0
    if not weight.any():
        raise ValueError("No labelled notes in the training folds")
    net = stringnet.Weigher(x.shape[2], about.shape[1])
    best = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.03)
    slope = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.multinomial(weight, 512, replacement=True)
        loss = nn.functional.cross_entropy(net(x[i], about[i], can[i]), string[i].long(), label_smoothing=0.02)
        best.zero_grad()
        loss.backward()
        best.step()
        slope.step()
    net.eval()
    if fold is None:
        return net.state_dict()
    with torch.no_grad():
        return {s: torch.log_softmax(net(*(torch.from_numpy(z) for z in seen[s][:3])), 1).numpy() for s in rest}


def strings(d, costs):
    """The string of each input note, or -1 if the hand could not play it."""
    from leadsheet.guitar import tab
    nodes = [{"start": float(a), "end": float(b), "pitch": int(p), "i": i}
             for i, (a, b, p) in enumerate(zip(d["start"], d["end"], d["pitch"]))]
    if "conf" in d:
        for n, conf in zip(nodes, d["conf"]):
            n["conf"] = float(conf)
    found = np.full(len(nodes), -1)
    for n in tab.place(nodes, costs, d["opens"]):
        found[n["i"]] = n["string"]
    return found


def placed(job):
    """The share of notes placed on the tab's string."""
    song, costs = job
    d = read(song, "notes")
    return 100 * float(np.mean(strings(d, costs) == d["string"]))


def report(name, said, pool):
    names = sorted(said)
    notes = {s: read(s, "notes") for s in names}

    def through(share):
        return np.array(pool.map(placed, [(s, (1 - share) * np.minimum(notes[s]["engine"], 60) - share * np.maximum(said[s], -60)) for s in names]))

    def by_fret(a, b):
        got = []
        for s in names:
            d = notes[s]
            fret = d["pitch"] - d["opens"][d["string"]]
            rows = (fret >= a) & (fret <= b)
            if rows.sum() >= train.LEAST:
                got.append((said[s].argmax(1) == d["string"])[rows].mean())
        return 100 * np.mean(got)

    print(f"{name}, {len(names)} songs. Before the placing: " + ", ".join(f"{k} {by_fret(a, b):.1f}" for k, (a, b) in train.WHERE.items()))
    engine = through(0)
    low = engine < 70
    print(f"  the engine alone {engine.mean():.2f}")
    for share in SHARES:
        got = through(share)
        change = got - engine
        print(f"  the network's share {share}: {got.mean():.2f}, {(change > 0.5).sum()} songs up, {(change < -0.5).sum()} down "
              f"({(change < -3).sum()} by more than 3); the {low.sum()} songs under 70%: {engine[low].mean():.1f} -> {got[low].mean():.1f}", flush=True)


def export(path, runs, seen, artists, pool):
    """For validation or deployment only. Fit the weighers on out-of-fold predictions of train songs."""
    import torch

    def group(run):
        states = []
        for k in range(data.FOLDS):
            state = torch.load(train.RUNS / run / f"fold{k}.pt", map_location="cpu", weights_only=True)
            stringnet.like(state)  # only single-note networks can use this inference path
            states.append({n: v.half() if v.is_floating_point() else v for n, v in state.items()})
        return states

    listeners = [group(r) for r in runs]
    weighers = pool.map(weigh, [(None, seed, seen, artists, 1500) for seed in range(2)])
    with np.load(stretch.USUAL) as f:
        usual = torch.from_numpy(f["usual"])
    torch.save(dict(listeners=listeners, weighers=weighers, usual=usual, runs=runs), path)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=["notes", "hear", "weigh"])
    ask.add_argument("name", nargs="?", help="the run to hear with, or the name of what is weighed together")
    ask.add_argument("--runs", nargs="+", default=[])
    ask.add_argument("--habit", default="habit", help="the run that only knows the pitches")
    ask.add_argument("--evidence", type=float, default=0, help="extra weight of the first listener beyond pitch alone")
    ask.add_argument("--export", type=Path, help="write the ensemble for validation instead of scoring train songs")
    ask.add_argument("--jobs", type=int, default=5)
    a = ask.parse_args()
    if a.export and a.evidence:
        ask.error("set string_evidence at inference time for an exported model")
    if a.what == "weigh" and not a.runs:
        ask.error("weigh needs --runs")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with get_context("spawn").Pool(a.jobs) as pool:
        if a.what == "notes":
            return pool.map(notes, [s for s in catalog.train_songs() if catalog.tab_of(s.id)], chunksize=1)
        artists = known()
        if a.what == "hear":
            return pool.map(hear, [(s, artist, a.name) for s, artist in artists.items()], chunksize=1)
        missing = [s for s in artists if any(not (FOLDER / f"{s}.{r}.npy").exists() for r in (*a.runs, a.habit))]
        if not artists or missing:
            raise ValueError(f"Incomplete whole-song comparison: {len(missing)} of {len(artists)} songs lack predictions")
        if not stretch.USUAL.exists():
            stretch.usual(guess(s, a.runs[0]) for s in artists)
        pool.map(measure, [(s, a.runs[0]) for s in artists], chunksize=1)
        seen = dict(zip(artists, pool.map(views, [(s, a.runs, a.habit) for s in artists], chunksize=1)))
        if a.export:
            return export(a.export, [a.habit, *a.runs], seen, artists, pool)
        said = {}
        for part in pool.map(weigh, [(k, seed, seen, artists, 1500) for seed in range(2) for k in range(data.FOLDS)], chunksize=1):
            for s, x in part.items():
                said[s] = said.get(s, 0) + x / 2
        if a.evidence:
            for song in said:
                first, plain = (np.load(FOLDER / f"{song}.{name}.npy") for name in (a.runs[0], a.habit))
                said[song] += a.evidence * stringnet.evidence(read(song, "notes"), first, plain)
        with open(FOLDER / f"{a.name}.weighed.pkl", "wb") as f:
            pickle.dump(said, f)
        report(a.name, said, pool)


if __name__ == "__main__":
    main()
