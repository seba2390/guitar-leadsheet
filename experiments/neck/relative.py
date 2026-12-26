"""Small pitch-equivariant rankers over second-by-second activity, no upstream fit."""
import argparse
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .profiles import WAYS
from .cache import ROOT, catalog, fold, tn, score, tabs, data
from .evidence import summary


def maps():
    out = []
    for s in catalog.lessons():
        with np.load(ROOT/f"maps-{s.id}.npz") as f:
            if f["fold"] != fold(s.artist):
                raise ValueError(s.id)
            out.append(dict(f))
    return out


class Relative(nn.Module):
    """The same score function for every location on the pitch axis."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.window = 42
        self.read = nn.Sequential(nn.Linear(self.window*4, 64), nn.GELU(), nn.Dropout(.4),
                                  nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 6))
        self.register_buffer("ways", torch.tensor(WAYS[:78]))

    def forward(self, x):
        x = x.square().mean(1)
        x = (x / x.sum(2, keepdim=True).clamp(min=1e-5)).sqrt()*8
        views = x.unfold(2, self.window, 1).transpose(1, 2).flatten(2)
        s = self.read(views)
        if self.mode == "pattern":
            return s[:, 27:40].transpose(1, 2).flatten(1)
        if self.mode == "strings":
            return s[:, self.ways-12, torch.arange(6, device=x.device)].sum(2)
        raise ValueError(self.mode)


def prepare(ms):
    target = np.array([next((i for i, w in enumerate(WAYS[:78]) if np.array_equal(w, d["truth"])), -1) for d in ms])
    lengths = np.array([d["x"].shape[1] for d in ms])
    folds = np.array([int(d["fold"]) for d in ms])
    x = np.concatenate([d["x"].transpose(1, 0, 2) for d in ms])
    return [torch.as_tensor(z, device="cuda") for z in (target, folds, lengths, lengths.cumsum()-lengths, x)]


def learn(vals, k, seed, mode, steps=250, batch=64):
    torch.manual_seed(seed)
    net = Relative(mode).cuda()
    target, folds, lengths, start, x = vals
    rows = torch.where((folds != k) & (target >= 0))[0]
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.1, fused=True)
    order = rows[torch.randint(len(rows), (steps, batch), device=x.device)]
    prior = torch.as_tensor(tn.USUAL[:78], device=x.device, dtype=x.dtype)
    for i, pick in enumerate(order):
        at = start[pick, None] + (torch.rand(batch, 32, device=x.device)*lengths[pick,None]).long()
        sample = x[at] * (torch.rand(batch, 1, 1, 128, device=x.device) > .10)
        sample *= 1+.2*torch.randn(batch,1,1,128,device=x.device)
        pred = net(sample)
        # Reweight shifts rather than teaching the network to always choose the origin.
        loss = F.cross_entropy(pred+prior, target[pick], label_smoothing=.02)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        at = start[:, None] + (torch.linspace(0, .99999, 128, device=x.device)*lengths[:,None]).long()
        return net(x[at]).cpu().numpy(), float(loss)


def run(ms, mode, steps, seeds, profile=False):
    t = time.monotonic()
    vals = prepare(ms)
    print("prepared", time.monotonic()-t)
    folds = vals[1].cpu().numpy()
    out = np.zeros((seeds,len(ms),78))
    for k in range(1 if profile else 5):
        for seed in range(seeds):
            t = time.monotonic()
            pred, loss = learn(vals, k, seed, mode, steps)
            out[seed, folds==k] = pred[folds==k]
            print(k, seed, round(time.monotonic()-t, 3), round(loss, 3), torch.cuda.max_memory_allocated()//2**20)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pattern","strings"])
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--profile", action="store_true")
    args = p.parse_args()
    ms = maps()
    out = run(ms, **vars(args))
    if not args.profile:
        ds = data()
        for i, values in enumerate([*out, out.mean(0)]):
            summary(ds, str(i), values[:len(ds)] + tn.USUAL[:78], WAYS[:78], True)
