"""Compare identical pools and SGD budgets. Use only fixed listeners before the split."""
import argparse
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.common.folds import fold
from .audio import ROOT, roster
from .identity import affinity, anchors, encode
from .pretrain import encoder


def read_rows():
    rows = []
    for song in roster():
        token = None
        for source in ("real", "mix"):
            path = ROOT / source / (song.id + ".npz")
            if not path.exists() and token is not None and not np.any(rows[-1]["y"][:, 0] >= 0):
                continue
            with np.load(path) as file:
                row = dict(file)
            if int(row["fold"]) != fold(song.artist) or (source == "mix" and row["parent"] != token):
                raise ValueError("Different input or artist fold")
            token = row["token"]
            row.update(song=song.id, mix=source == "mix")
            row["anchor"] = anchors(row["t"], row["p"], row["x"], row["audio"].astype("f"))
            rows.append(row)
    return rows


def context(t, p):
    ix = np.arange(len(t))[:, None] + np.arange(-5, 6)
    ix = ix.clip(0, len(t) - 1)
    dt = t[ix] - t[:, None]
    return np.stack([np.clip(dt * 5, -1, 1), np.clip((p[ix] - p[:, None]) / 12, -2, 2)], 2), ix


def cuda(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float)


def tensors(rows):
    offset = 0
    for r in rows:
        a = cuda(r["audio"])
        level, contrast, pan = a.unbind(2)
        local = torch.cat([level.mean(-1), contrast.mean(-1), pan.mean(-1),
                           level[:, :, 1:4].mean(2), contrast[:, :, 1:4].mean(2)], -1)
        r["local"] = torch.cat([cuda(r["x"]), local.flatten(1)], 1)
        delta, around = context(r["t"], r["p"])
        r["dt"] = cuda(delta)
        r["near"] = torch.as_tensor(around + offset, device="cuda")
        r["span"] = slice(offset, offset + len(a))
        offset += len(a)
    return [torch.cat([r[name] for r in rows]) for name in ("local", "dt", "near")]


def fingerprints(rows, kind, k):
    model = None
    if kind == "ssl":
        model = encoder().cuda()
        model.load_state_dict(torch.load(ROOT / "ssl" / f"{k}.pt", weights_only=True))
        model.eval()
    bank = [encode(r, model) for r in rows]
    features = []
    for i, r in enumerate(rows):
        j = i
        if kind == "wrong":
            j = next((i + a) % len(rows) for a in range(1, len(rows))
                     if int(rows[(i + a) % len(rows)]["fold"]) not in (k, int(r["fold"]))
                     and not rows[(i + a) % len(rows)]["mix"])
        anchors0 = tuple(x[rows[j]["anchor"]] for x in bank[j])
        x = affinity(*bank[i], anchors0, kind)
        if kind == "shuffle":
            x = x[np.random.default_rng(42).permutation(len(x))]
        features.append(x)
    return torch.cat(features)


class Reader(nn.Module):
    def __init__(self, width, sequence, paired=False):
        super().__init__()
        self.sequence = sequence
        self.local = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Dropout(.15), nn.Linear(96, 64), nn.SiLU())
        self.stroke = nn.Sequential(nn.Linear(66, 48), nn.SiLU(), nn.Linear(48, 32))
        self.output = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 31))
        if paired:
            self.pair = encoder()

    def forward(self, x, dt, near, i):
        if self.sequence:
            h = self.local(x[near[i]])
            support = self.stroke(torch.cat([h, dt[i]], -1)).amax(1)
            h = h[:, 5]
        else:
            h = self.local(x[i])
            support = self.stroke(torch.cat([h, dt[i, 5]], -1))
        return self.output(torch.cat([h, support], -1))


def pairs(rows):
    """Fixed, blind enrollment bank per query. Never cross a song boundary."""
    data, indices = [], []
    rng = np.random.default_rng(16)
    for r in rows:
        z = encode(r)[2]
        a = r["anchor"]
        allowed = abs(r["t"][:, None] - r["t"][a]) >= 6
        allowed &= (z @ z[a].T).cpu().numpy() < .985
        scores = rng.random(allowed.shape) * allowed
        top = np.argsort(-scores, axis=1)[:, :8]
        bank = np.full((len(z), 8), -1)
        bank[:, :top.shape[1]] = a[top] + r["span"].start
        bank[allowed.sum(1) < 8] = -1
        indices.append(bank)
        data.append(cuda(r["audio"]))
    return torch.cat(data), torch.tensor(np.concatenate(indices), device="cuda")


def similarity(net, audio, bank, i):
    index = bank[i]
    query = F.normalize(net.pair(audio[i]), dim=1)
    safe = torch.where(index >= 0, index, i[:, None])
    anchors = F.normalize(net.pair(audio[safe].flatten(0, 1)), dim=1)
    values = (query[:, None] * anchors.view(len(i), 8, -1)).sum(-1)
    return values.mean(1) * (index[:, 0] >= 0)


def train(rows, inputs, fp, k, seq, mix, seed, steps, enrollment=None):
    torch.manual_seed(seed)
    local, dt, near = inputs
    x = torch.cat([local, fp], 1)
    y = torch.tensor(np.concatenate([r["y"] for r in rows]), device="cuda")
    def pool(injected):
        return torch.cat([torch.arange(r["span"].start, r["span"].stop, device="cuda")
                          for r in rows if int(r["fold"]) != k and r["mix"] == injected])
    real, added = pool(False), pool(True)
    real = real[y[real, 0] >= 0]
    added = added[y[added, 0] >= 0]
    x = ((x - x[real].mean(0)) / x[real].std(0).clamp(min=.05)).clamp(-5, 5)
    net = Reader(x.shape[1], seq, enrollment is not None).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    lr = torch.optim.lr_scheduler.OneCycleLR(opt, .004, total_steps=steps)
    weights = cuda([.85, 1., 1.])
    for _ in range(steps):
        def draw(ix, n):
            return ix[torch.randint(len(ix), (n,), device="cuda")]
        i = torch.cat([draw(real, 960), draw(added if mix else real, 64)])
        out = net(x, dt, near, i)
        target = y[i]
        loss = F.cross_entropy(out[:, :3], target[:, 0], weight=weights)
        if enrollment is not None:
            # Learn compatibility with remote anchors only from matched main and other attacks.
            sim = similarity(net, *enrollment, i)
            contrast = F.softplus(torch.where(target[:, 0] == 2, -5., 5.) * sim)
            loss = loss + .2 * (contrast * (target[:, 0] > 0)).mean()
        for column, left, right, w in [(1, 3, 9, .18), (2, 9, 29, .08), (3, 29, 31, .12)]:
            loss = loss + w * F.cross_entropy(out[:, left:right], target[:, column], ignore_index=-1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
    net.eval()
    with torch.no_grad():
        for r in rows:
            if int(r["fold"]) == k and not r["mix"]:
                ix = torch.arange(r["span"].start, r["span"].stop, device="cuda")
                out = net(x, dt, near, ix)
                if enrollment is not None:
                    sim = torch.cat([similarity(net, *enrollment, batch) for batch in ix.split(1024)])
                    out[:, 2] += .8 * sim
                    out[:, 1] -= .8 * sim
                yield r, out.cpu().numpy()


def fit(rows, inputs, name, seed, steps):
    start = perf_counter()
    dest = ROOT / f"{name}{seed}"
    dest.mkdir()
    kind = name.replace("seq", "").replace("mix", "") or "plain"
    enrollment = pairs(rows) if kind == "pair" else None
    fp = inputs[0].new_zeros((len(inputs[0]), 6))
    for k in range(5):
        if kind not in ("plain", "pair") and (k == 0 or kind in ("ssl", "wrong")):
            fp = fingerprints(rows, kind, k)
        for r, out in train(rows, inputs, fp, k, "seq" in name, "mix" in name, seed, steps, enrollment):
            if not np.isfinite(out).all():
                raise ValueError("Invalid prediction")
            np.savez(dest / (r["song"] + ".npz"), logits=out, p=r["p"], t=r["t"], fold=k, token=r["token"])
    print(name, seed, perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=450)
    args = parser.parse_args()
    rows = read_rows()
    inputs = tensors(rows)
    print("anchors", np.percentile([len(r["anchor"]) for r in rows if not r["mix"]], [0, 50, 100]))
    for name in args.names:
        fit(rows, inputs, name, args.seed, args.steps)
