"""Train the network, and test it on artists it never heard.

python -m models.stringnet.train NAME --share songs=.55 guitarset=.15 made=.3 --why "what this run should show"
python -m models.stringnet.train --show            # every run, by where on the neck
python -m models.stringnet.train NAME --first ...  # the first training, on sources without songs, that the others start from

A run is five networks, each without a fifth of the artists (`fold`, the same split as train_fingering), and lies in
models/stringnet/weights/NAME/. When all five are there its scores go into runs.csv, which is committed.
`--folds 0 1` trains only those, so that several can run at once."""
import argparse
import csv
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import data

LOG = Path(__file__).with_name("runs.csv")
RUNS = Path(__file__).with_name("weights")  # the networks; those that matter are committed
WHERE = {"all": (0, 99), "0-4": (0, 4), "5-7": (5, 7), "8-9": (8, 9), "10+": (10, 99)}  # frets
COLUMNS = ["date", "run", "commit", "shares", "evenly", "steps", "from", "clips", "songs", *WHERE, "single", "why"]
LEAST = 15  # clips of a kind before a song counts in its average


def scores(right, d):
    """The average over songs of the share of clips with the right string, by fret and for notes that sound alone."""
    def mean(rows):
        songs, which = np.unique(d["song"], return_inverse=True)
        of = [right[rows & (which == i)].mean() for i in range(len(songs)) if (rows & (which == i)).sum() >= LEAST]
        return round(100 * float(np.mean(of)), 1) if of else ""
    fret = d["fret"]
    return {**{k: mean((fret >= a) & (fret <= b)) for k, (a, b) in WHERE.items()}, "single": mean(d["n"] == 1)}


def answers(name, d):
    """What a network that never heard the artist says of each clip of songs.npz; None until all five folds are there."""
    if (RUNS / name / "net.npy").exists():  # one that heard no songs at all
        return np.load(RUNS / name / "net.npy")
    folds = np.array([data.fold(a) for a in d["artist"]])
    out = np.zeros((len(folds), 6), np.float32)
    for k in range(data.FOLDS):
        f = RUNS / name / f"fold{k}.npy"
        if not f.exists():
            return None
        out[folds == k] = np.load(f)
    return out


def commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=LOG.parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def write(row):
    """Puts a run into runs.csv, in place of an earlier one of that name."""
    rows = read()
    rows = [r for r in rows if r["run"] != row["run"]] + [{k: str(row.get(k, "")) for k in COLUMNS}]
    with open(LOG, "w", newline="") as f:
        out = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read():
    if not LOG.exists():
        return []
    with open(LOG, newline="") as f:
        return list(csv.DictReader(f))


def show():
    keys = ["run", *WHERE, "single", "clips", "why"]
    print("  ".join(f"{k:>6s}" if k != "run" else f"{k:26s}" for k in keys))
    for r in read():
        print("  ".join(f"{r[k]:>6s}" if k != "run" else f"{r[k]:26s}" for k in keys))


def record(name, setup, d):
    said = answers(name, d)
    if said is None:
        return None
    got = scores(said.argmax(1) == d["string"], d)
    write({"date": datetime.date.today().isoformat(), "run": name, "commit": setup["commit"], "evenly": "yes" if setup["evenly"] else "",
           "shares": " ".join(f"{k}={v:g}" for k, v in setup["shares"].items()), "steps": setup["steps"], "from": setup["from"],
           "clips": setup["clips"], "songs": len(np.unique(d["song"])), "why": setup["why"], **got})
    return got


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name", nargs="?")
    ask.add_argument("--share", nargs="+", default=["songs=.55", "guitarset=.15", "made=.3"], metavar="SOURCE=PART")
    ask.add_argument("--evenly", action="store_true", help="draw each pitch as often from every string (data.even)")
    ask.add_argument("--steps", type=int, default=5000)
    ask.add_argument("--from", dest="start", default="first", help="the run to start from, or 'nothing'")
    ask.add_argument("--first", action="store_true", help="one network that hears no songs, for others to start from; tested on all")
    ask.add_argument("--folds", type=int, nargs="+", default=list(range(data.FOLDS)))
    ask.add_argument("--threads", type=int, default=4)
    ask.add_argument("--gpu", action="store_true", help="train on the graphics card (CUDA)")
    ask.add_argument("--fast", action="store_true", help="CUDA graph and fused AdamW with pre-drawn batches")
    ask.add_argument("--bf16", action="store_true", help="CUDA mixed precision, keeping the loss and weights in float32")
    ask.add_argument("--size", type=int, nargs=2, default=[48, 256], metavar=("CHANNELS", "HIDDEN"), help="of the network")
    ask.add_argument("--batch", type=int, default=128, help="clips in a step")
    ask.add_argument("--why", default="")
    ask.add_argument("--deaf", action="store_true", help="only the pitch and the tuning: what habit alone gives (the run `habit`)")
    ask.add_argument("--show", action="store_true")
    a = ask.parse_args()
    if a.show or not a.name:
        return show()
    if (a.fast or a.bf16) and not a.gpu:
        ask.error("--fast and --bf16 need --gpu")
    if a.deaf and (a.fast or a.start != "nothing"):
        ask.error("--deaf goes with --from nothing and without --fast")
    if not a.gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    import torch
    from . import model
    torch.set_num_threads(a.threads)
    shares = {k: float(v) for k, v in (s.split("=") for s in a.share)}
    if a.first and any(k in ("songs", "new") or k.startswith("band") for k in shares):
        ask.error("--first learns from no songs, or the five networks would have heard the artists they are tested on")
    mix, into = data.Mixture(shares, a.evenly), RUNS / a.name
    into.mkdir(parents=True, exist_ok=True)
    where = "cuda" if a.gpu else "cpu"
    mix.notes = {k: v.to(where) for k, v in mix.notes.items()}
    setup = {"deaf": a.deaf, "fast": a.fast, "bf16": a.bf16, "shares": shares, "evenly": a.evenly, "steps": a.steps, "size": a.size, "batch": a.batch, "from": "nothing" if a.first else a.start, "why": a.why, "commit": commit(),
             "clips": int(sum(len(mix.at[k]) for k in shares))}
    (into / "setup.json").write_text(json.dumps(setup, indent=1) + "\n")
    for k in [None] if a.first else a.folds:
        out, began = into / ("net" if a.first else f"fold{k}"), time.time()
        if out.with_suffix(".npy").exists():
            continue
        torch.manual_seed(k or 0)
        net = model.StringNet(not a.deaf, channels=a.size[0], hidden=a.size[1])
        if setup["from"] != "nothing":
            net.load_state_dict(torch.load(RUNS / a.start / "net.pt"))
        net = model.fit(mix.notes, mix.weights(-1 if a.first else k), net, a.steps, size=a.batch, seed=k or 0, where=where,
                        fast=a.fast, bf16=a.bf16)
        torch.save({n: v.cpu() for n, v in net.state_dict().items()}, out.with_suffix(".pt"))
        rows = mix.at["songs"] if a.first else mix.heard_later(k)
        said = model.says(net, mix.notes, rows)
        np.save(out.with_suffix(".npy"), said)
        print(f"{a.name} {'' if a.first else f'without fold {k}'}: {100 * (said.argmax(1) == mix.songs['string'][rows]).mean():.1f}% of the "
              f"clips it never heard, {time.time() - began:.0f} s", flush=True)
    print(record(a.name, setup, mix.songs) or "the other folds are still to come")


if __name__ == "__main__":
    main()
