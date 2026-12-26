"""Learn a frozen timbre metric on disjoint passage artists, independently per outer fold."""
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import catalog, run
from benchmark.admission.isolated import who
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch
from models.common.folds import fold
from .audio import ROOT, paths, read, roster, spectrum


def examples(song):
    sub, mix, alone, wide, cents = paths(song)
    tab, fit, _ = run.lined_up(song.id)
    if not tab.spans:
        raise ValueError("Expected admitted passage")
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    net = features.guitar_notes(wide, sub)["all"]
    notes, _ = chooser.heard_by_all(net, features.whole_band(wide, sub), None)
    t, p = (np.array([n[k] for n in notes]) for k in ("start", "pitch"))
    inside = run.taught(tab, fit, (t - .12) / speed, .53 / speed)
    if not inside.any():
        return None
    offset = cents / 100 if speed == 1 else 0
    return np.stack([spectrum(read(path), t[inside], p[inside] + offset) for path in (mix, alone)], 1)


def encoder():
    return nn.Sequential(nn.Flatten(), nn.Linear(432, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, 32))


def learn(data, k):
    torch.manual_seed(110 + k)
    model = encoder().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(500):
        x = data[torch.randint(len(data), (384,), device="cuda")]
        def perturb():
            mask = torch.rand(len(x), 2, 1, 6, 12, device="cuda") > .25
            return F.normalize(model(mask * x + .08 * torch.randn_like(x)), dim=-1)
        logits = perturb() @ perturb().T / .08
        loss = F.cross_entropy(logits, torch.arange(len(x), device="cuda"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(), float(loss.detach())


if __name__ == "__main__":
    start = perf_counter()
    dest = ROOT / "ssl"
    dest.mkdir()
    whole = {who(s.artist) for s in roster()}
    pool = [(fold(s.artist), examples(s)) for s in catalog.lessons() if who(s.artist) not in whole]
    for k in range(5):
        x = np.concatenate([a for f, a in pool if f != k and a is not None])
        model, loss = learn(torch.tensor(x, device="cuda"), k)
        torch.save(model.state_dict(), dest / f"{k}.pt")
        print(k, len(x), loss, perf_counter() - start)
