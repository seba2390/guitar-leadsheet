"""Does a song teach its own strings? The notes we are sure of train a small classifier of that recording's tone, which then judges
the other notes. The song is cut in blocks of time; no note is judged by one that learned from its own block.

python -m experiments.string_sound.own_tone --also ears4 lentmore fast-evidence [--listener fast48]
python -m experiments.string_sound.own_tone --found --also found1     # the same for the notes the engine finds itself"""
import argparse
import os
import pickle
from multiprocessing import get_context

import numpy as np

from leadsheet.guitar import stringnet
from models.stringnet import data, found, train, whole

BLOCKS = 10


def tones(song, artist, listener, home, d):
    """What the listener's last layer but one makes of each note."""
    import torch
    torch.set_num_threads(1)
    path = home.FOLDER / f"{song}.{listener}.tone.npy"
    if not path.exists():
        net = stringnet.like(torch.load(train.RUNS / listener / f"fold{data.fold(artist)}.pt", map_location="cpu")).eval()
        kept = []
        net.o[1].register_forward_hook(lambda module, given, out: kept.append(torch.cat((given[0][:, 64:], out), 1)))
        stringnet.says(net, stringnet.inputs(d), np.arange(len(d["pitch"])))
        np.save(path, torch.cat(kept).numpy().astype(np.float16))
    return np.load(path).astype(np.float32)


def judge(tone, pitch, can, said, start, trust=1., rounds=250):
    """notes x 6 logarithms of a softmax over the strings that can play each note, learned from the song's other blocks."""
    import torch
    torch.manual_seed(0)
    x = tone - tone.mean(0)
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    x = u[:, :24] * np.sqrt(len(x)) * (s[:24] > 1e-3 * s[0])
    high = ((pitch - pitch.mean()) / 12)[:, None]
    x = torch.from_numpy(np.c_[x, high, high ** 2, np.ones(len(x))].astype(np.float32))
    p = np.where(can, np.exp(said - said.max(1, keepdims=True)), 0)
    p = torch.from_numpy((p / np.maximum(p.sum(1, keepdims=True), 1e-9)).astype(np.float32))
    can = torch.from_numpy(can)
    block = np.minimum((np.argsort(np.argsort(start, kind="stable")) * BLOCKS) // len(start), BLOCKS - 1)
    choice = (can.sum(1) > 1).float() * (p.max(1).values - 0.5).clamp(min=0) * 2 * torch.as_tensor(trust, dtype=torch.float32)
    weight = torch.stack([choice * torch.from_numpy(block != b) for b in range(BLOCKS)])  # one classifier for each block left out
    weight = weight / weight.sum(1, keepdim=True).clamp(min=1e-6)
    w = torch.zeros(BLOCKS, x.shape[1], 6, requires_grad=True)
    best = torch.optim.Adam([w], 0.03)
    for _ in range(rounds):
        out = torch.log_softmax((x @ w).masked_fill(~can, -1e4), 2)
        loss = -(weight * (p * out.clamp(min=-50)).sum(2)).sum() + 0.003 * (w[:, :-1] ** 2).sum()
        best.zero_grad()
        loss.backward()
        best.step()
    with torch.no_grad():
        out = torch.log_softmax((x @ w).masked_fill(~can, -1e4), 2).numpy()
    return out[block, np.arange(len(x))]


def one(job):
    song, artist, said, listener, shares, app = job
    import torch
    torch.set_num_threads(1)
    d = found.read(song) if app else whole.read(song, "notes")
    can = (d["pitch"][:, None] >= d["opens"]) & (d["pitch"][:, None] <= d["opens"] + 19)
    own = np.maximum(judge(tones(song, artist, listener, found if app else whole, d), d["pitch"], can, said, d["start"], d["conf"] if app else 1.), -8)
    count = d["string"] >= 0
    out = []
    for k in shares:
        mixed = said + k * own
        costs = -np.maximum(mixed - mixed.max(1, keepdims=True), -60)
        placed = whole.strings(d, (np.minimum(d["engine"], 60) + costs) / 2 if app else costs)
        out += [100 * (x == d["string"])[count].mean() for x in (mixed.argmax(1), placed)]
    many = (can.sum(1) > 1) & count
    out.append(100 * (own.argmax(1) == d["string"])[many].mean())
    return out


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--also", nargs="+", default=["ears4", "lentmore", "fast-evidence"])
    ask.add_argument("--listener", default="fast48")
    ask.add_argument("--found", action="store_true")
    ask.add_argument("--jobs", type=int, default=30)
    a = ask.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    runs, home = [], found if a.found else whole
    for name in a.also:
        parts = sorted(home.FOLDER.glob(f"{name}.fold?.pkl"))
        runs.append({s: x for f in parts for s, x in pickle.loads(f.read_bytes()).items()} if parts
                    else pickle.loads((home.FOLDER / f"{name}.weighed.pkl").read_bytes()))
    if a.found:  # (the strings, whose each note is)
        runs = [{s: x[0] if isinstance(x, tuple) else x for s, x in r.items()} for r in runs]
    shares = (0, .1, .25, .5, 1.)
    with get_context("spawn").Pool(a.jobs) as pool:
        rows = np.array(pool.map(one, [(s, artist, np.mean([np.maximum(r[s], -30) for r in runs], 0), a.listener, shares, a.found)
                                       for s, artist in home.known().items()], chunksize=1))
    print("the song's own tone alone, where there is a choice:", rows[:, -1].mean().round(2))
    for i, k in enumerate(shares):
        up = rows[:, 2 * i + 1] - rows[:, 1]
        print(f"share {k}: {rows[:, 2 * i].mean():.2f} before the placing, {rows[:, 2 * i + 1].mean():.2f} after, {(up > .5).sum()} up, {(up < -.5).sum()} down")


if __name__ == "__main__":
    main()
