"""Cross-section timbre comparisons with no chooser or reference inputs."""
import numpy as np
import torch
from torch.nn import functional as F


def anchors(t, p, x, a):
    """Strongest sustained agreement per second, with reachable concurrent pitches."""
    wide = np.maximum(x[:, 3], x[:, 15])
    alone = np.maximum(x[:, 27], x[:, 39])
    held = np.maximum(x[:, 28], x[:, 40])
    contrast = a[:, 1, 1, 2:4, :5].mean((1, 2))
    clean = ((wide > .55) & (alone > .65) & (held > .4) & (contrast > .25)
             & (p >= 37) & (p <= 83))
    strength = wide * alone * held * np.clip(contrast, 0, 1)
    pool = {}
    for i in np.flatnonzero(clean):
        left, right = np.searchsorted(t, t[i] + np.array([-.04, .04]))
        chord = p[left:right][clean[left:right]]
        if len(chord) > 6 or np.ptp(chord) > 30:
            continue
        slot = int(t[i])
        if slot not in pool or strength[i] > strength[pool[slot]]:
            pool[slot] = i
    return np.array(list(pool.values()), int)


def template(a):
    # timbre, transient vs. lead-in, decay, prominence above sidebands, pan
    level, contrast, pan = a.unbind(2)
    attack = level[:, :, 1:3].mean(2)
    return F.normalize(torch.cat([attack - attack.mean(2, keepdim=True), attack - level[:, :, 0],
                                  level[:, :, -1] - attack, contrast[:, :, 1:4].mean(2),
                                  3 * pan[:, :, 1:4].mean(2)], -1).flatten(1))


def affinity(t, p, z, bank, kind):
    """Use multiple remote examples, suppress copies and abstain without agreement."""
    bt, bp, bz = bank
    if len(bt) < 6:
        return z.new_zeros((len(t), 6))
    cosine = z @ bz.T
    gap = (p[:, None] - bp).abs()
    valid = (t[:, None] - bt).abs() >= 6
    valid &= cosine < .985
    similarity = torch.exp(-gap / 5) if kind == "pitch" else cosine
    columns = []
    for mask in (valid, valid & (gap > 2)):
        best, index = similarity.masked_fill(~mask, -2).topk(4)
        coherence = (bz[index[:, 0]] * bz[index[:, 1]]).sum(-1)
        enough = (mask.sum(1) >= 6) & (coherence > .15)
        mean = (similarity * mask).sum(1) / mask.sum(1).clamp(min=1)
        out = torch.stack([best.mean(1), mean, coherence], 1)
        columns.append(out * enough[:, None])
    return torch.cat(columns, 1)


@torch.no_grad()
def encode(row, model=None):
    a = torch.tensor(row["audio"], device="cuda", dtype=torch.float)
    t = torch.as_tensor(row["t"], device="cuda", dtype=torch.float)
    p = torch.as_tensor(row["p"], device="cuda", dtype=torch.float)
    z = template(a) if model is None else F.normalize(model(a))
    return t, p, z
