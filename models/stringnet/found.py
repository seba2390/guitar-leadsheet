"""The reader for the notes the engine itself finds: some of the guitarist's are missing, other players' and false ones come in.

It learns from SynthTab's guitars with the rest of the band mixed in. Each note borrows the sound of a real note the engine
found: one of that string and pitch, or, for a note that isn't the guitarist's, one that no guitar of the tab plays.
First benchmark.run hears the train recordings and experiments.string_sound.transcribed --prepare lines them up.

python -m models.stringnet.found bands                            # SynthTab's songs, cut into parts
python -m models.stringnet.found hear --runs fast48 even          # what the listeners make of those notes
python -m models.stringnet.found NAME --fold K [--own STEPS]      # by the artists that aren't in fold K
python -m models.stringnet.found NAME --all                       # by all of them, for the app
python -m models.stringnet.found NAME --save                      # the app's model, and the five that score the train songs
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
from leadsheet.guitar.reader import in_order, kinds
from ..common import synthtab
from . import data, reader, stretch, train, whole

FOLDER = data.FOLDER / "transcribed"
SHARES = (0., .3, .5, .7, 1.)
SHARDS = 24  # that SynthTab's songs are cut into, so that no process holds them all
NOBODY = 6  # the string of a note that isn't the guitarist's


def known(held=None):
    folder = FOLDER if held is None else FOLDER / f"fold{held}"
    return {s.id: s.artist for s in catalog.lessons() if (folder / f"{s.id}.npz").exists()}


def unseen(artist, folder=catalog.DATA):
    """The networks that never heard this artist, as `--export` without a file writes them."""
    return folder / f"stringnet-fold{data.fold(artist)}.pt"


def read(song, folder=FOLDER):
    with np.load(folder / f"{song}.npz") as f:
        d = {k: f[k] for k in f.files}
    fret = d["pitch"] - d["opens"][d["string"].clip(min=0)]
    d["match"] = d["string"] >= 0
    d["string"] = np.where(d["match"] & (fret >= 0) & (fret <= tab.MAX_FRET), d["string"], -1)
    return d


def hear(job):
    song, k, runs = job
    torch.set_num_threads(1)
    folder = FOLDER / f"fold{k}"
    path = folder / f"{song}.{'.'.join(runs)}.pkl"
    d = read(song, folder)
    x, rows = stringnet.inputs(d), np.arange(len(d["pitch"]))

    def of(run):
        net = stringnet.like(torch.load(train.RUNS / run / f"fold{k}.pt", map_location="cpu")).eval()
        return stringnet.says(net, x, rows)

    plain, *answers = map(of, ["habit", *runs])
    with np.load(stretch.USUAL) as f:
        out = in_order(d, *kinds(d, plain, answers, f["usual"]))
    path.write_bytes(pickle.dumps({**out, "string": d["string"][out["order"]], "own": d["match"][out["order"]], "tuned": bool(d["tuned"])}))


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
                start, pitch, _, _, string, opens, who = hands.band(song(rng), rng, {}, whose=True)
                order = fingering.in_order(start, pitch)
                while len(order) < n:  # half a minute after half a minute of what the same hand plays
                    order = np.concatenate([order, order + len(start)])
                    start = np.concatenate([start, start + start.max() - start.min() + 1])
                    pitch, string, who = np.tile(pitch, 2), np.tile(string, 2), np.tile(who, 2)
                at = order[rng.integers(len(order) - n + 1):][:n]
                rows.append((start[at], pitch[at], string[at], np.subtract(opens, reader.STANDARD), who[at] == hands.GUITARIST))
            time, pitch, string, off, own = (np.stack(x) for x in zip(*rows))
            yield torch.from_numpy(time - time[:, :1]).float(), torch.from_numpy(pitch.astype(int)), torch.from_numpy(string.astype(int)), torch.from_numpy(off), torch.from_numpy(own)


def from_crowds(lenders, workers, seed, where="cuda"):
    ready = iter(torch.utils.data.DataLoader(Crowds(seed), batch_size=None, num_workers=workers, prefetch_factor=8, multiprocessing_context="fork"))

    def draw(n, b):
        time, pitch, string, off, own = (x.to(where, non_blocking=True) for x in next(ready))
        sound, about, there = lenders.lend(torch.where(string < 0, NOBODY, string), (pitch - torch.where(string < 0, 0, off.gather(1, string.clamp(min=0)))).clamp(0, 127))
        there &= torch.rand(len(pitch), 1, device=where) > 0.1
        return time, pitch, string, sound, about, there, off, own
    return draw


def sure(said, own):
    """How often a note of the guitarist's gets more than one that isn't (the area under the ROC curve)."""
    rank = np.argsort(np.argsort(said, kind="stable")) + 1.
    n, m = own.sum(), (~own).sum()
    return (rank[own].sum() - n * (n + 1) / 2) / max(n * m, 1)


def placed(job):
    song, (said, whose), use = job
    d = read(song)
    if use:
        d["conf"] = whose
    costs = np.minimum(d["engine"], 60)
    out = []
    for share in SHARES:
        found = whole.strings(d, (1 - share) * costs - share * np.maximum(said, -60))
        out.append(100 * (found == d["string"])[d["match"]].mean())
    return bool(d["standard"]), bool(d["tuned"]), out


def score(name, jobs, use):
    said = pickle.loads((FOLDER / f"{name}.weighed.pkl").read_bytes())
    with get_context("spawn").Pool(jobs) as pool:
        rows = pool.map(placed, [(*x, use) for x in said.items()], chunksize=1)
    print(f"{name}: matched notes on the tab's string{', the guitarist first' if use else ''}, by the network's share", *SHARES)
    for group, which in dict(all=lambda s, t: True, standard=lambda s, t: s, tuned=lambda s, t: t, wrongly=lambda s, t: not t).items():
        x = [r for s, t, r in rows if which(s, t)]
        print(f"  {group:10s}{len(x):4d}", np.round(np.mean(x, 0), 2), flush=True)


def save(name, runs):
    """The app's model, with all listeners and the reader that has seen every train artist, and the five that score the train songs,
    each with the networks that never heard a fifth of the artists."""
    def group(run, folds):
        states = [torch.load(train.RUNS / run / f"fold{k}.pt", map_location="cpu") for k in folds]
        return [{k: v.half() if v.is_floating_point() else v for k, v in s.items()} for s in states]

    clips = {str(s) for s in data.load("songs")[1]["song"]}
    catalog.demand(clips, name)
    with np.load(stretch.USUAL) as f:
        usual = torch.from_numpy(f["usual"])
    for k in (None, *range(data.FOLDS)):
        read = torch.load(train.RUNS / name / ("net.pt" if k is None else f"fold{k}.pt"), map_location="cpu")
        listeners = [group(run, range(data.FOLDS) if k is None else [k]) for run in ("habit", *runs)]
        torch.save(dict(listeners=listeners, readers=[read], usual=usual, runs=runs),
                   stringnet.WEIGHTS if k is None else catalog.DATA / f"stringnet-fold{k}.pt")
    catalog.keep_learned("string_model", [s for s in catalog.lessons() if s.id in clips | set(known())])


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name")
    ask.add_argument("--runs", nargs="+", default=["fast48", "even"])
    ask.add_argument("--fold", type=int)
    ask.add_argument("--all", action="store_true")
    ask.add_argument("--save", action="store_true")
    ask.add_argument("--before", default="before")
    ask.add_argument("--steps", type=int, default=4000)
    ask.add_argument("--own", type=int, default=0)
    ask.add_argument("--pace", type=float, default=3e-4)
    ask.add_argument("--blur", type=float, default=0.3)
    ask.add_argument("--practice", action="store_true", help="the practice songs lend their sounds too")
    ask.add_argument("--look", action="store_true", help="test it every 500 steps")
    ask.add_argument("--workers", type=int, default=12)
    ask.add_argument("--score", action="store_true")
    ask.add_argument("--jobs", type=int, default=30)
    a = ask.parse_args()
    artists = known(a.fold)
    if a.name == "bands":
        songs = pickle.loads((data.FOLDER / "synthtab.pkl").read_bytes())
        (data.FOLDER / "bands").mkdir(exist_ok=True)
        for i in range(SHARDS):
            (data.FOLDER / "bands" / f"{i}.pkl").write_bytes(pickle.dumps(songs[i::SHARDS]))
        return
    if a.name == "hear":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        with get_context("spawn").Pool(a.jobs) as pool:
            return pool.map(hear, [(s, k, a.runs) for k in range(data.FOLDS) for s in known(k)], chunksize=1)
    if a.save:
        return save(a.name, a.runs)
    if a.score:
        said = {}
        for k in range(data.FOLDS):
            said.update(pickle.loads((FOLDER / f"{a.name}.fold{k}.pkl").read_bytes()))
        (FOLDER / f"{a.name}.weighed.pkl").write_bytes(pickle.dumps(said))
        for use in (False, True):
            score(a.name, a.jobs, use)
        return
    if (a.fold is None) != a.all:
        ask.error("one of --fold K and --all")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(a.fold if a.fold is not None else data.FOLDS)
    songs = {}
    for s, artist in artists.items():
        k = data.fold(artist) if a.all else a.fold
        songs[s] = pickle.loads((FOLDER / f"fold{k}" / f"{s}.{'.'.join(a.runs)}.pkl").read_bytes())
    seen, rest = ([s for s in songs if (data.fold(artists[s]) != a.fold) == other] for other in (True, False))
    lent = [{**songs[s], "string": np.where(songs[s]["string"] < 0, NOBODY, songs[s]["string"])} for s in seen if songs[s]["tuned"]]
    if a.practice:  # their notes are the guitarist's, and get the chances of being so that such notes got
        rng, chance = np.random.default_rng(0), np.concatenate([songs[s]["about"][songs[s]["own"], 5] for s in seen])
        for s in reader.practice(a.runs):
            if a.all or s["fold"] != a.fold:
                lent.append({**s, "about": np.c_[s["about"], rng.choice(chance, len(s["pitch"]))].astype(np.float32)})
    crowds = from_crowds(reader.Lenders(lent, "cuda", a.blur), a.workers, a.fold or 0)  # its processes start before the network is made
    before = torch.load(train.RUNS / a.before / "net.pt", map_location="cpu")["state"]
    net = reader.Reader(1 + 2 * len(a.runs), 6).cuda()
    net.load_state_dict({k: v for k, v in before.items() if not k.startswith("ear.0")}, strict=False)

    def right(when):
        got = {s: reader.says(net, songs[s], "cuda") for s in rest}
        if not rest:
            return
        score = [(got[s][0][songs[s]["order"]].argmax(1) == songs[s]["string"])[songs[s]["string"] >= 0].mean() for s in rest]
        whose = [sure(got[s][1][songs[s]["order"]], songs[s]["own"]) for s in rest]
        before = [sure(songs[s]["about"][:, 5], songs[s]["own"]) for s in rest]
        print(f"fold {a.fold} {when}: {100 * np.mean(score):.2f}% right before the placing, {len(rest)} songs; whose it is "
              f"{100 * np.mean(whose):.1f}% (the engine {100 * np.mean(before):.1f}%)", flush=True)
        return got

    learn = partial(reader.learn, net)
    learn([crowds], a.steps, a.pace, seed=(a.fold or 0) + 1, say=f"fold {a.fold}: ", look=right if a.look else None)
    got = right("from the tabs")
    if not a.all:
        (FOLDER / f"{a.name}.tabs.fold{a.fold}.pkl").write_bytes(pickle.dumps(got))
    if a.own:
        learn([crowds, reader.from_ours([songs[s] for s in seen])], a.own, a.pace / 3, seed=(a.fold or 0) + 11, say=f"fold {a.fold}, ours: ")
        got = right("from our songs too")
    if not a.all:
        (FOLDER / f"{a.name}.fold{a.fold}.pkl").write_bytes(pickle.dumps(got))
    folder = train.RUNS / a.name
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(dict(size=net.size, state={k: v.half().cpu() for k, v in net.state_dict().items()}), folder / ("net.pt" if a.all else f"fold{a.fold}.pt"))


if __name__ == "__main__":
    main()
