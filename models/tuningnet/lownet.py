"""Hears in the raw spectrum which notes the guitar plays, above all the low ones, which today are often the bass's.

It sees the spectrum of the guitar, of what is left without the bass, and of the bass, around each pitch and its overtones, and
treats every pitch alike. The tab says what is right. From what it hears, the clues are counted again (clues.py).

python -m models.tuningnet.lownet train --fold K
python -m models.tuningnet.lownet score"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from leadsheet.guitar import tuningfinder
from ..common.folds import FOLDS
from ..stringnet import data
from . import clues, vote
from .spectra import FOLDER, LOWEST, PER

RUNS = Path(__file__).with_name("weights") / "lownet"
TIMES = (-12, 0, 12, 19, 24, 28, 31)       # the octave below, the note, and its overtones, in semitones
CROP, WIDTH = 384, 48
PITCHES = len(clues.PITCH)


class LowNet(nn.Module):
    """b x 3 x lines x moments -> b x 2 x pitches x moments: struck here, sounding here"""

    def __init__(self, width=WIDTH, drop=.2):
        super().__init__()
        self.first = nn.Conv2d(3 * len(TIMES), width, (7, 5), stride=(PER, 1), padding=(2, 2))
        self.more = nn.ModuleList(nn.Sequential(nn.GroupNorm(1, width), nn.GELU(), nn.Dropout2d(drop),
                                                nn.Conv2d(width, width, (3, 3), padding=(1, d), dilation=(1, d))) for d in (1, 2, 4, 8, 16))
        self.out = nn.Sequential(nn.GroupNorm(1, width), nn.GELU(), nn.Conv2d(width, 2, 1))

    def forward(self, x):
        lines = x.shape[2]
        moved = []
        for by in TIMES:
            s = by * PER
            moved.append(F.pad(x[:, :, max(s, 0):lines + min(s, 0)], (0, 0, max(-s, 0), max(s, 0))))
        x = self.first(torch.cat(moved, 1))
        for layer in self.more:
            x = x + layer(x)
        return self.out(x)


def load():
    out = []
    for d in vote.songs():
        with np.load(FOLDER / f"{d['id']}.npz") as f:
            x, notes, step = f["x"], f["notes"], float(f["step"])
        want = np.zeros((2, PITCHES, x.shape[2]), np.float16)
        for a, b, p, *_ in notes:
            i, a, b = int(p) - LOWEST, int(a / step), int(b / step) + 1
            if 0 <= i < PITCHES and 0 <= a < x.shape[2]:
                want[0, i, max(a - 1, 0):a + 3] = 1
                want[1, i, a:b] = 1
        inside = slice(max(int(notes[:, 0].min() / step) - 5, 0), int(notes[:, 1].max() / step) + 5)
        out.append({"id": d["id"], "fold": d["fold"], "x": torch.from_numpy(x[..., inside]), "want": torch.from_numpy(want[..., inside])})
    return out


def learn(fold, steps, where="cuda"):
    songs = [s for s in load()]
    known = [s for s in songs if s["fold"] != fold and s["x"].shape[2] > CROP]
    torch.manual_seed(fold)
    net = LowNet().to(where)
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
    slope = torch.optim.lr_scheduler.OneCycleLR(best, 2e-3, total_steps=steps, pct_start=.1)
    began, seen = time.time(), 0.
    for step in range(steps):
        x, want = [], []
        for i in torch.randint(len(known), (12,)).tolist():
            s = known[i]
            a = int(torch.randint(s["x"].shape[2] - CROP, ()))
            x.append(s["x"][..., a:a + CROP])
            want.append(s["want"][..., a:a + CROP])
        x, want = torch.stack(x).to(where).float(), torch.stack(want).to(where).float()
        by = int(torch.randint(-6, 7, ()))                         # every pitch is treated alike; the edges move
        x, want = torch.roll(x, by * PER, 2), torch.roll(want, by, 2)
        x = (x + .06 * torch.randn(len(x), 3, 1, 1, device=where)) * (x > 0)
        with torch.autocast(where, torch.bfloat16):
            out = net(x)
        loss = F.binary_cross_entropy_with_logits(out.float(), want, pos_weight=torch.tensor(3., device=where))
        best.zero_grad()
        loss.backward()
        best.step()
        slope.step()
        seen += loss.detach()
        if (step + 1) % 500 == 0:
            print(f"{fold}: {step + 1} steps, loss {float(seen) / 500:.4f}, {time.time() - began:.0f} s", flush=True)
            seen = 0.
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half().cpu() for k, v in net.state_dict().items()}, RUNS / f"fold{fold}.pt")
    net.eval()
    made = {}
    with torch.no_grad():
        for d in vote.songs():
            if d["fold"] == fold:
                with np.load(FOLDER / f"{d['id']}.npz") as f:
                    x = torch.from_numpy(f["x"]).to(where).float()[None]
                parts = [torch.sigmoid(net(x[..., max(a - 64, 0):a + 2048 + 64])[..., min(a, 64):][..., :min(2048, x.shape[-1] - a)].float()) for a in range(0, x.shape[-1], 2048)]
                made[d["id"]] = torch.cat(parts, -1)[0].cpu().numpy().astype(np.float16)
    np.savez(RUNS / f"fold{fold}.npz", **made)


def signs(heard):
    """tunings x numbers, from pitches x moments of chances"""
    out = []
    for kind in (0, 1):
        for power in (1, 2, 4):
            h = np.log1p(3000 * (heard[kind].astype(np.float32) ** power).mean(1))
            at = lambda k: clues.by_pitch(h, vote.OPENS[:, 0] + k)
            under = np.max([at(-k) for k in (1, 2, 3, 4, 5)], 0)
            out += [at(0), under, at(0) - under, at(2) - at(0), at(1), clues.by_pitch(h - np.convolve(h, np.ones(7) / 7, "same"), vote.OPENS).mean(1)]
    return np.stack(out, 1)


def area(says, right):
    rank = np.argsort(np.argsort(says, kind="stable")) + 1.
    n, m = right.sum(), (~right).sum()
    return (rank[right].sum() - n * (n + 1) / 2) / (n * m)


def score():
    from .train import kind
    songs, made = vote.songs(), {}
    for k in range(FOLDS):
        with np.load(RUNS / f"fold{k}.npz") as f:
            made.update({i: f[i] for i in f.files})
    old_says, new_says, right = [], [], []
    for d in songs:                       # whose are the low notes the engine wrote down?
        with np.load(FOLDER / f"{d['id']}.npz") as f:
            step, faster = float(f["step"]), float(f["faster"])
        rows, h = d["rows"], made[d["id"]]
        low = np.flatnonzero((rows[:, 2] >= 28) & (rows[:, 2] < 46))
        at = np.clip((rows[low, 0] / faster / step).astype(int), 1, h.shape[2] - 4)
        chance = np.array([h[0, int(p) - LOWEST, a - 1:a + 4].max() for p, a in zip(rows[low, 2], at)])
        if 10 < (d["string"][low] >= 0).sum() < len(low) - 10:
            r = d["string"][low] >= 0
            right.append(len(low))
            old_says.append(area(rows[low, 3], r))
            new_says.append(area(chance, r))
    print(f"low notes, the guitar's above the others': by the engine {100 * np.mean(old_says):.1f}%, by this network {100 * np.mean(new_says):.1f}% ({len(right)} songs)")
    x = np.array([signs(made[d["id"]]) for d in songs])
    np.savez(data.FOLDER / "tuning-lownet.npz", ids=[d["id"] for d in songs], x=x)
    truth, kinds = [tuple(d["opens"]) for d in songs], np.array([kind(d["opens"]) for d in songs])
    usually, old = np.repeat(np.log(tuningfinder.USUAL)[None], len(songs), 0), np.array([d["finder"] for d in songs])
    clues.tell("the network's low notes, alone", x, songs, usually, truth, kinds)
    before = clues.tell("today's finder", None, songs, old, truth, kinds)
    clues.tell("+ the network's low notes", x, songs, old, truth, kinds, before)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("train", "score"))
    ask.add_argument("--fold", type=int, nargs="+", default=[0])
    ask.add_argument("--steps", type=int, default=2000)
    a = ask.parse_args()
    for k in a.fold if a.what == "train" else ():
        learn(k, a.steps)
    if a.what == "score":
        score()


if __name__ == "__main__":
    main()
