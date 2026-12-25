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

import numpy as np

from benchmark import catalog, tabs
from ..fingering.train import unseen
from . import clips, data, songs, stretch, train

FOLDER = data.FOLDER / "whole"
WORST = -9.0      # the least a string is given, as a logarithm
HIGHEST = songs.HIGHEST
SHARES = (0.5, 0.7, 1.0)  # of the network in the final choice, against the engine
CLIPS = ("P", "M", "O", "near")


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
    from leadsheet import fingering
    from leadsheet.tuning import Guitar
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
    out = []
    for i, p in enumerate(pitch):
        now = np.minimum(end, min(max(end[i], start[i] + 0.05), start[i] + 0.15)) - np.maximum(start, start[i] - 0.03) > 0.03
        others = sorted({int(q) for q in pitch[now & (pitch != p)]})
        at, rise = clips.attack(sound, start[i], p)
        picture, envelope, told = clips.clip(sound, at, p)
        out.append({"P": picture, "M": envelope, "O": clips.overlap(p, others), "near": clips.neighbours(p, others), "n": len(others) + 1,
                    "rise": rise, "rel": clips.clearness(sound, at, p, others), "share": told["share"]})
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(path, start=beat, end=stop, pitch=pitch, string=string, opens=opens, engine=engine,
             **{k: np.stack([o[k] for o in out]) if k in CLIPS else np.array([o[k] for o in out]) for k in out[0]})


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
    net = model.StringNet(sound="conv.0.weight" in state)
    net.load_state_dict(state)
    x = {k: torch.from_numpy(d[k]) for k in CLIPS}
    x.update(midi=torch.from_numpy(d["pitch"]).long(), fret=torch.from_numpy(d["pitch"][:, None] - d["opens"]).long())
    np.save(path, model.says(net.eval(), x, np.arange(len(d["pitch"]))))


def guess(song, run):
    """(a song's notes, how likely the run finds each string)"""
    return read(song, "notes"), np.exp(np.load(FOLDER / f"{song}.{run}.npy"))


def measure(job):
    """How well the stretch of each note's overtones fits each string, the run's answers being the first guess."""
    song, run = job
    path = FOLDER / f"{song}.{run}.stretch.npz"
    if not path.exists():
        fits, sharp = stretch.fits(*guess(song, run))
        np.savez(path, fits=fits, sharp=sharp)


def logs(x):
    """Made to add up to one: rows x 6 logarithms."""
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def below(x, can):
    """How far each string is under the best one."""
    return np.where(can, np.maximum(x - np.where(can, x, -99).max(1, keepdims=True), WORST), WORST)


def in_reach(start, fret, said, can, seconds, width=2.0):
    """For each note and string, how well its fret goes with where the hand probably is for the notes around it."""
    out, likely, is_open = np.zeros((len(start), 6)), np.exp(said) * can, fret == 0
    first, last = np.searchsorted(start, start - seconds), np.searchsorted(start, start + seconds)
    for i in range(len(start)):
        around = np.r_[max(first[i], i - 24):i, i + 1:min(last[i], i + 25)]
        if len(around):
            far = (fret[around][None] - fret[i][:, None, None]) / width
            fits = (likely[around][None] * np.where(is_open[around][None], 0.6, np.exp(-far ** 2 / 2))).sum(2)
            near = np.exp(-np.abs(start[around] - start[i]) / seconds * 1.5)
            out[i] = (np.log(fits + 0.03) * near).sum(1) / near.sum()
    return np.where(is_open, 0, out - np.where(can, out, WORST).max(1, keepdims=True))


def views(job):
    """What is known of a song's notes: (a row for each string of each note, a row for each note, strings that can play it,
    the tab's string)."""
    song, runs, habit = job
    d = read(song, "notes")
    fret, start = d["pitch"][:, None] - d["opens"], d["start"]
    can = (fret >= 0) & (fret <= HIGHEST)
    engine = logs(np.where(can, -d["engine"], -60))
    plain = np.load(FOLDER / f"{song}.{habit}.npy")  # from the pitch alone
    clear = (np.clip(d["rel"], 0.05, 1.5) * np.clip(d["rise"], 1, 10))[:, None]
    _, which, count = np.unique(d["pitch"], return_inverse=True, return_counts=True)

    def elsewhere(x):
        """the same of all notes of this pitch in the song, the clear ones counting most"""
        total, weight = np.zeros((len(count), 6)), np.zeros((len(count), 1))
        np.add.at(total, which, np.where(can, np.clip(x, WORST, 9), 0) * clear)
        np.add.at(weight, which, clear)
        return (total / weight)[which]

    pulled = read(song, f"{runs[0]}.stretch")
    each = [below(engine, can), in_reach(start, fret, engine, can, 1.5), fret / 12, (fret == 0) * 1.0, pulled["fits"], elsewhere(pulled["fits"])]
    of_note = [np.minimum(d["n"], 6) / 6, np.clip(d["rise"], -5, 20) / 10, np.clip(d["rel"], 0, 2), d["share"], np.full(len(fret), d["share"].mean()),
               np.sort(engine, 1)[:, -1], np.log1p(count[which]) / 5, pulled["sharp"]]
    together = 0
    for run in runs:
        said = logs(np.where(can, np.load(FOLDER / f"{song}.{run}.npy"), -60))
        heard = np.where(can, said - plain, 0)  # beyond habit
        each += [below(said, can), below(elsewhere(said), can), below(heard, can), below(elsewhere(heard), can)]
        doubt = -(np.exp(said) * said).sum(1)
        of_note += [doubt, np.full(len(fret), doubt.mean()), np.sort(said, 1)[:, -1]]
        together = together + said / len(runs)
    each += [in_reach(start, fret, together, can, 1.5), in_reach(start, fret, together, can, 6.0), in_reach(start, fret, logs(engine + 0.5 * together), can, 4.0)]
    return np.stack(each, 2).astype(np.float32), np.stack(of_note, 1).astype(np.float32), can, d["string"]


def weigh(job):
    """A small network that weighs it all, learned from the other artists' songs: {song: rows x 6 logarithms}."""
    fold, seed, seen, artists, steps = job
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    learn, rest = ([s for s in seen if (data.fold(artists[s]) != fold) == other] for other in (True, False))
    if not rest:
        return {}
    x, about, can, string = (torch.from_numpy(np.concatenate([seen[s][j] for s in learn])) for j in range(4))
    weight = torch.from_numpy(np.concatenate([np.full(len(seen[s][3]), len(seen[s][3]) ** -0.7) for s in learn]))

    class Weigher(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain, self.deep = nn.Linear(x.shape[2], 1), nn.Sequential(nn.Linear(x.shape[2] + about.shape[1], 48), nn.ReLU(), nn.Dropout(0.1),
                                                                            nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.plain.weight)
            self.plain.weight.data[0, 0] = 1  # it starts as the engine

        def forward(self, x, about, can):
            both = torch.cat([x, about[:, None].expand(-1, 6, -1)], 2)
            return (self.plain(x) + self.deep(both))[..., 0].masked_fill(~can, -1e4)

    net = Weigher()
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
    with torch.no_grad():
        return {s: torch.log_softmax(net(*(torch.from_numpy(z) for z in seen[s][:3])), 1).numpy() for s in rest}


def placed(job):
    """The share of the notes the engine's placing puts on the tab's string, for these costs."""
    from leadsheet import tab
    song, costs = job
    d = read(song, "notes")
    found = [{"start": float(a), "end": float(b), "pitch": int(p), "i": i} for i, (a, b, p) in enumerate(zip(d["start"], d["end"], d["pitch"]))]
    on = {n["i"]: n["string"] for n in tab.place(found, costs, d["opens"])}
    return 100 * float(np.mean([on.get(i, -1) == s for i, s in enumerate(d["string"])]))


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


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=["notes", "hear", "weigh"])
    ask.add_argument("name", nargs="?", help="the run to hear with, or the name of what is weighed together")
    ask.add_argument("--runs", nargs="+", default=[])
    ask.add_argument("--habit", default="habit", help="the run that only knows the pitches")
    ask.add_argument("--jobs", type=int, default=5)
    a = ask.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with get_context("spawn").Pool(a.jobs) as pool:
        if a.what == "notes":
            return pool.map(notes, [s for s in catalog.train_songs() if catalog.tab_of(s.id)], chunksize=1)
        artists = known()
        if a.what == "hear":
            return pool.map(hear, [(s, artist, a.name) for s, artist in artists.items()], chunksize=1)
        artists = {s: v for s, v in artists.items() if all((FOLDER / f"{s}.{r}.npy").exists() for r in (*a.runs, a.habit))}
        if not stretch.USUAL.exists():
            stretch.usual(guess(s, a.runs[0]) for s in artists)
        pool.map(measure, [(s, a.runs[0]) for s in artists], chunksize=1)
        seen = dict(zip(artists, pool.map(views, [(s, a.runs, a.habit) for s in artists], chunksize=1)))
        said = {}
        for part in pool.map(weigh, [(k, seed, seen, artists, 1500) for seed in range(2) for k in range(data.FOLDS)], chunksize=1):
            for s, x in part.items():
                said[s] = said.get(s, 0) + x / 2
        with open(FOLDER / f"{a.name}.weighed.pkl", "wb") as f:
            pickle.dump(said, f)
        report(a.name, said, pool)


if __name__ == "__main__":
    main()
