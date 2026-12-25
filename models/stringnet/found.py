"""The reader for the notes the engine itself finds: some of the guitarist's are missing, other players' and false ones come in.

It learns from SynthTab's guitars with the rest of the band mixed in. Each note borrows the sound of a real note the engine
found: one of that string and pitch, or, for a note that isn't the guitarist's, one that no guitar of the tab plays.
First benchmark.run hears the train recordings and experiments.string_sound.transcribed --prepare lines them up.

python -m models.stringnet.found bands                            # SynthTab's songs, cut into parts
python -m models.stringnet.found hear --runs fast48 even          # what the listeners make of those notes
python -m models.stringnet.found NAME --fold K [--own STEPS]      # by the artists that aren't in fold K
python -m models.stringnet.found NAME --score                     # matched notes on the tab's string, after the engine's placing"""
import argparse
import os
import pickle
from functools import partial
from multiprocessing import get_context

import numpy as np
import torch

from benchmark import catalog
from leadsheet.guitar import fingering, stringnet, tab
from leadsheet.guitar.tuning import Guitar
from ..common import synthtab
from . import data, reader, stretch, train, whole

FOLDER = data.FOLDER / "transcribed"
SHARES = (0., .3, .5, .7, 1.)
SHARDS = 24  # that SynthTab's songs are cut into, so that no process holds them all
NOBODY = 6  # the string of a note that isn't the guitarist's


def known():
    return {s.id: s.artist for s in catalog.train_songs() if (FOLDER / f"{s.id}.npz").exists()}


def read(song):
    with np.load(FOLDER / f"{song}.npz") as f:
        d = {k: f[k] for k in f.files}
    fret = d["pitch"] - d["opens"][d["string"].clip(min=0)]
    d["match"] = d["string"] >= 0
    d["string"] = np.where(d["match"] & (fret >= 0) & (fret <= tab.MAX_FRET), d["string"], -1)
    return d


def hear(job):
    song, artist, runs = job
    torch.set_num_threads(1)
    path = FOLDER / f"{song}.heard.pkl"
    d = read(song)
    x, rows = stringnet.inputs(d), np.arange(len(d["pitch"]))
    fret = d["pitch"][:, None] - d["opens"]
    can = (fret >= 0) & (fret <= stringnet.FRETS)

    def of(run):
        net = stringnet.like(torch.load(train.RUNS / run / f"fold{data.fold(artist)}.pt", map_location="cpu")).eval()
        return stringnet.logs(np.where(can, stringnet.says(net, x, rows), -60))

    plain, *answers = map(of, ["habit", *runs])
    with np.load(stretch.USUAL) as f:
        fits, sharp = stretch.fits(d, np.exp(answers[0]), f["usual"])
    kinds = [np.where(can, fits, 0)]
    for said in answers:
        kinds += [np.where(can, (said - plain).clip(-8, 8) / 3, 0), stringnet.below(said, can) / 5]
    about = np.stack([np.clip(d["rel"], 0, 2), np.clip(d["rise"], -5, 20) / 10, d["share"], sharp, np.minimum(d["n"], 6) / 6, d["conf"]], 1)
    guitar = Guitar(tuple(int(p) for p in d["opens"]), 0)
    order = fingering.in_order(d["start"], d["pitch"])
    path.write_bytes(pickle.dumps(dict(
        time=d["start"][order], pitch=(d["pitch"] - guitar.by)[order], string=d["string"][order], sound=np.stack(kinds, 2)[order].astype(np.float32),
        about=about[order].astype(np.float32), off=np.subtract(guitar.strings, reader.STANDARD), order=order, tuned=bool(d["tuned"]))))


class Crowds(torch.utils.data.IterableDataset):
    """Windows of what an engine might find of SynthTab's songs, made up by many processes."""

    def __init__(self, seed):
        self.seed = seed

    def __iter__(self):
        from ..fingering import train as hands
        me = torch.utils.data.get_worker_info().id
        rng = np.random.default_rng([self.seed, me])
        songs = [(None, *s[1:]) for s in pickle.loads((data.FOLDER / "bands" / f"{(me + self.seed * 5) % SHARDS}.pkl").read_bytes())]
        song = synthtab.picker(songs, lambda s: sum(len(g[0]) for g in s[1]))
        while True:
            n = int(rng.choice([128, 256, 512]))
            b = reader.LENGTHS[n]
            rows = []
            while len(rows) < b:
                start, pitch, _, _, string, opens = hands.band(song(rng), rng, {})
                order = fingering.in_order(start, pitch)
                while len(order) < n:  # half a minute after half a minute of what the same hand plays
                    order = np.concatenate([order, order + len(start)])
                    start = np.concatenate([start, start + start.max() - start.min() + 1])
                    pitch, string = np.tile(pitch, 2), np.tile(string, 2)
                at = order[rng.integers(len(order) - n + 1):][:n]
                rows.append((start[at], pitch[at], string[at], np.subtract(opens, reader.STANDARD)))
            time, pitch, string, off = (np.stack(x) for x in zip(*rows))
            yield torch.from_numpy(time - time[:, :1]).float(), torch.from_numpy(pitch.astype(int)), torch.from_numpy(string.astype(int)), torch.from_numpy(off)


def from_crowds(lenders, workers, seed, where="cuda"):
    ready = iter(torch.utils.data.DataLoader(Crowds(seed), batch_size=None, num_workers=workers, prefetch_factor=8, multiprocessing_context="fork"))

    def draw(n, b):
        time, pitch, string, off = (x.to(where, non_blocking=True) for x in next(ready))
        sound, about, there = lenders.lend(torch.where(string < 0, NOBODY, string), (pitch - torch.where(string < 0, 0, off.gather(1, string.clamp(min=0)))).clamp(0, 127))
        there &= torch.rand(len(pitch), 1, device=where) > 0.1
        return time, pitch, string, sound, about, there, off
    return draw


def placed(job):
    song, said = job
    d = read(song)
    costs = np.minimum(d["engine"], 60)
    out = []
    for share in SHARES:
        found = whole.strings(d, (1 - share) * costs - share * np.maximum(said, -60))
        out.append(100 * (found == d["string"])[d["match"]].mean())
    return bool(d["standard"]), bool(d["tuned"]), out


def score(name, jobs):
    said = pickle.loads((FOLDER / f"{name}.weighed.pkl").read_bytes())
    with get_context("spawn").Pool(jobs) as pool:
        rows = pool.map(placed, list(said.items()), chunksize=1)
    print(f"{name}: matched notes on the tab's string, by the network's share", *SHARES)
    for group, which in dict(all=lambda s, t: True, standard=lambda s, t: s, tuned=lambda s, t: t, wrongly=lambda s, t: not t).items():
        x = [r for s, t, r in rows if which(s, t)]
        print(f"  {group:10s}{len(x):4d}", np.round(np.mean(x, 0), 2), flush=True)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name")
    ask.add_argument("--runs", nargs="+", default=["fast48", "even"])
    ask.add_argument("--fold", type=int)
    ask.add_argument("--before", default="before")
    ask.add_argument("--steps", type=int, default=4000)
    ask.add_argument("--own", type=int, default=0)
    ask.add_argument("--pace", type=float, default=3e-4)
    ask.add_argument("--blur", type=float, default=0.3)
    ask.add_argument("--look", action="store_true", help="test it every 500 steps")
    ask.add_argument("--workers", type=int, default=12)
    ask.add_argument("--score", action="store_true")
    ask.add_argument("--jobs", type=int, default=30)
    a = ask.parse_args()
    artists = known()
    if a.name == "bands":
        songs = pickle.loads((data.FOLDER / "synthtab.pkl").read_bytes())
        (data.FOLDER / "bands").mkdir(exist_ok=True)
        for i in range(SHARDS):
            (data.FOLDER / "bands" / f"{i}.pkl").write_bytes(pickle.dumps(songs[i::SHARDS]))
        return
    if a.name == "hear":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with get_context("spawn").Pool(a.jobs) as pool:
            return pool.map(hear, [(s, artist, a.runs) for s, artist in artists.items()], chunksize=1)
    if a.score:
        said = {}
        for k in range(data.FOLDS):
            said.update(pickle.loads((FOLDER / f"{a.name}.fold{k}.pkl").read_bytes()))
        (FOLDER / f"{a.name}.weighed.pkl").write_bytes(pickle.dumps(said))
        return score(a.name, a.jobs)
    torch.set_float32_matmul_precision("high")
    songs = {s: pickle.loads((FOLDER / f"{s}.heard.pkl").read_bytes()) for s in artists}
    seen, rest = ([s for s in songs if (data.fold(artists[s]) != a.fold) == other] for other in (True, False))
    lent = [{**songs[s], "string": np.where(songs[s]["string"] < 0, NOBODY, songs[s]["string"])} for s in seen if songs[s]["tuned"]]
    crowds = from_crowds(reader.Lenders(lent, "cuda", a.blur), a.workers, a.fold)  # its processes start before the network is made
    before = torch.load(train.RUNS / a.before / "net.pt", map_location="cpu")["state"]
    net = reader.Reader(1 + 2 * len(a.runs), 6).cuda()
    net.load_state_dict({k: v for k, v in before.items() if not k.startswith("ear.0")}, strict=False)

    def right(when):
        got = {s: reader.says(net, songs[s]) for s in rest}
        score = [(got[s][songs[s]["order"]].argmax(1) == songs[s]["string"])[songs[s]["string"] >= 0].mean() for s in rest]
        print(f"fold {a.fold} {when}: {100 * np.mean(score):.2f}% right before the placing", flush=True)
        return got

    learn = partial(reader.learn, net)
    learn([crowds], a.steps, a.pace, seed=a.fold + 1, say=f"fold {a.fold}: ", look=right if a.look else None)
    got = right("from the tabs")
    (FOLDER / f"{a.name}.tabs.fold{a.fold}.pkl").write_bytes(pickle.dumps(got))
    if a.own:
        learn([crowds, reader.from_ours([songs[s] for s in seen])], a.own, a.pace / 3, seed=a.fold + 11, say=f"fold {a.fold}, ours: ")
        got = right("from our songs too")
    (FOLDER / f"{a.name}.fold{a.fold}.pkl").write_bytes(pickle.dumps(got))
    folder = train.RUNS / a.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(size=net.size, state={k: v.half() for k, v in net.state_dict().items()}), folder / f"fold{a.fold}.pt")


if __name__ == "__main__":
    main()
