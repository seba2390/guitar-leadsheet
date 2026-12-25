"""Today's finder as it is, but told by the network for the raw spectrum (lownet.py) which of the low notes are the guitar's.

python -m models.tuningnet.better_notes --jobs 40"""
import argparse
from multiprocessing import Pool

import numpy as np

from benchmark import catalog, run
from leadsheet.guitar import tuningfinder as finder
from leadsheet.sound import separate
from ..common.folds import FOLDS
from ..stringnet import data
from ..tuning import train as tuning
from . import vote
from .spectra import FOLDER, LOWEST
from .train import kind


def missed(h, rows, step, faster, least=.6):
    """low notes the network hears struck where the engine wrote none down"""
    out = []
    for i in range(28 - LOWEST, 46 - LOWEST):
        struck = h[0, i]
        top = np.flatnonzero((struck > least) & (struck >= np.maximum(np.r_[0, struck[:-1]], np.r_[struck[1:], 0])))
        near = rows[rows[:, 2] == i + LOWEST, 0]
        last = -1.
        for a in top:
            t = a * step * faster
            if t - last > .12 and (not len(near) or abs(near - t).min() > .12):
                out.append((t, t + .3, i + LOWEST, float(struck[a])))
                last = t
    return np.array(out).reshape(-1, 4)


def of_song(d):
    base = run.RUNS / d["id"] / "stems" / "htdemucs" / "mix" / "no_vocals.wav"
    low = (*separate.low_end(base), d["faster"])
    net = finder.load(finder.WEIGHTS)
    odds = lambda p: np.log(np.clip(p, 1e-3, .999) / (1 - np.clip(p, 1e-3, .999)))
    out = {}
    for how in ("as today", "low notes weighed by the network", "low notes by the network alone", "and those the engine missed"):
        rows = d["rows"].copy()
        loud = finder.loudness(rows, low)
        if how == "as today":
            heard, string_rows, string_loud = finder.whose(rows, loud, d["whose_net"]), rows, loud
        else:
            deep, says = rows[:, 2] < 48, odds(d["whose"][:, 0]) + 1
            if "missed" in how:
                more = missed(d["h"], rows, d["step"], d["faster"])
            rows[deep, 3] = 1 / (1 + np.exp(-(says if "alone" in how or "missed" in how else (says + odds(rows[:, 3])) / 2)))[deep]
            if "missed" in how:
                rows = np.concatenate([rows, more])
            heard, string_rows, string_loud = rows, rows, None if how != "low notes weighed by the network" else loud
        out[how] = dict(says=finder.looks(heard, net), strings=finder.strings_heard(*finder.lowest(string_rows, string_loud)), song=finder.sort_of_song(d["rows"]))
    return d["id"], out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    known, songs = {s.id: s for s in catalog.train_songs()}, []
    made = {}
    for k in range(FOLDS):
        with np.load(vote.ear.RUNS / "lownet" / f"fold{k}.npz") as f:
            made.update({i: f[i].astype(np.float32) for i in f.files})
    for d in vote.songs():
        with np.load(FOLDER / f"{d['id']}.npz") as f:
            step, faster = float(f["step"]), float(f["faster"])
        fold_net = finder.load(str(run.models(known[d["id"]])["tuning_model"]))
        songs.append({"id": d["id"], "rows": d["rows"], "whose": d["whose"], "h": made[d["id"]], "step": step, "faster": faster, "opens": tuple(int(o) for o in d["opens"]),
                      "fold": d["fold"], "part": known[d["id"]].part, "finder": d["finder"], "whose_net": fold_net})
    with Pool(ask.parse_args().jobs) as pool:
        got = dict(pool.imap_unordered(of_song, songs, chunksize=1))
    kinds = np.array([kind(d["opens"]) for d in songs])

    def tell(how, says):
        ok = np.array([tuning.OPENS[int(x.argmax())] == d["opens"] for x, d in zip(says, songs)])
        print(f"{how:44s} {ok.sum():3d} of {len(ok)}   " + ", ".join(f"{k} {ok[kinds == k].sum()}/{(kinds == k).sum()}" for k in ("standard", "drop", "lower", "capo", "open")), flush=True)
    tell("today's finder", [d["finder"] for d in songs])
    keep = {}
    for how in next(iter(got.values())):
        all_ = [{**got[d["id"]][how], "opens": d["opens"], "part": d["part"]} for d in songs]
        says = [None] * len(songs)
        for k in range(FOLDS):
            mix = tuning.learn_mix([s for s, d in zip(all_, songs) if d["fold"] != k])
            for i, (s, d) in enumerate(zip(all_, songs)):
                if d["fold"] == k:
                    x = finder.weigh(s["says"], s["strings"], s["song"], mix)
                    says[i] = x - np.logaddexp.reduce(x)
        tell(how + ", learned anew", says)
        keep[how] = np.array(says)
    np.savez(data.FOLDER / "tuning-better.npz", ids=[d["id"] for d in songs], **{k.replace(" ", "_").replace(",", ""): v for k, v in keep.items()})


if __name__ == "__main__":
    main()
