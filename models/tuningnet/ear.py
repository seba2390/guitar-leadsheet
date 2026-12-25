"""The ear: from the sound and the pitch of one note, which string and which fret, without being told the tuning.

An open string rings differently from a pressed one, and a thick string from a thin one. So a note says which open string it
belongs to: its pitch less its fret. `habit` is the same without sound; what the ear says beyond that is what it hears.
It learns from the clips of models/stringnet, without the artists of one fold.

python -m models.tuningnet.ear NAME --fold K
python -m models.tuningnet.ear habit:deaf=1,steps=2000 --fold K
python -m models.tuningnet.ear NAME --score"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from leadsheet.guitar.stringnet import LOWEST, PITCHES
from leadsheet.guitar.tuning import STANDARD
from ..stringnet import data

RUNS = Path(__file__).with_name("weights")
FRETS = 20          # 0 is what rings with the capo on
FAR = 8             # semitones an open string may be from standard tuning, capo included
SHARES = {"songs": .5, "new": .1, "guitarset": .1, "band": .3}


def possible(pitch):
    """notes x 6 x FRETS: whether the string would be near enough to its usual pitch"""
    opens = pitch[:, None, None] - torch.arange(FRETS, device=pitch.device)
    return (opens - torch.tensor(STANDARD, device=pitch.device)[:, None]).abs() <= FAR


class Ear(nn.Module):
    def __init__(self, sound=True, channels=48, hidden=256, drop=0.25, told=True):
        """`told`: the pitch. Without it, what is said of a string and fret holds for a guitar in any tuning."""
        super().__init__()
        self.sound, self.told = sound, told
        if sound:
            def layer(a, b, stride):
                return [nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
            self.conv = nn.Sequential(*layer(9, channels, (1, 2)), *layer(channels, channels, (2, 1)),
                                      *layer(channels, 2 * channels, (1, 2)), nn.Conv2d(2 * channels, 16, 1), nn.ReLU())
            self.a = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(16 * 12 * 6, hidden), nn.ReLU())
            self.m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 48, 32), nn.ReLU())
        self.p = nn.Sequential(nn.Linear(PITCHES + 61, 64), nn.ReLU())
        self.o = nn.Sequential(nn.Dropout(drop), nn.Linear(64 + (hidden + 32 if sound else 0), 128), nn.ReLU(), nn.Linear(128, 6 * FRETS))

    def forward(self, picture, envelope, overlap, near, midi):
        index = (midi - LOWEST).clamp(0, PITCHES - 1)
        x = self.p(torch.cat([torch.zeros(len(midi), PITCHES, device=midi.device).scatter_(1, index[:, None], float(self.told)), near], 1))
        if self.sound:
            x = torch.cat([x, self.a(self.conv(torch.cat([picture, overlap[:, None]], 1))), self.m(envelope)], 1)
        x = self.o(x).view(-1, 6, FRETS)
        return x.masked_fill(~possible(midi), -1e4) if self.told else x


def batch(notes, rows):
    return [notes[k][rows].float() if k != "midi" else notes[k][rows] for k in ("P", "M", "O", "near", "midi")]


@torch.no_grad()
def says(net, notes, rows):
    """rows x 6 x FRETS logarithms"""
    net.eval()
    return torch.cat([torch.log_softmax(net(*batch(notes, i)).flatten(1).float(), 1).clamp(min=-14).cpu() for i in rows.split(4096)]).view(-1, 6, FRETS)


def clips():
    mix = data.Mixture(SHARES)
    capo = np.concatenate([mix.known[name].get("capo", np.zeros(len(rows), int)) for name, rows in mix.at.items()])
    fret = mix.notes["fret"][torch.arange(mix.size), mix.notes["string"]] - torch.from_numpy(capo)
    good = (fret >= 0) & (fret < FRETS) & possible(mix.notes["midi"])[torch.arange(mix.size), mix.notes["string"], fret.clamp(0, FRETS - 1)]
    return mix, fret, good


def evenly(weight, pitch, is_open, most=20):
    """The weights, with open and pressed notes of a pitch drawn alike, so that the pitch alone doesn't say which it is."""
    cell = pitch * 2 + is_open
    now = np.bincount(cell, weight, minlength=256)
    want = np.where((now[::2] > 0) & (now[1::2] > 0), (now[::2] + now[1::2]) / 2, 0)[np.arange(256) // 2]
    want = np.where(want > 0, want, now)
    return weight * np.minimum(want / np.maximum(now, 1e-12), most)[cell]


def learn(name, fold, material, deaf=False, steps=4000, pace=1e-3, size=1024, drop=0.25, smooth=0., even=False, fresh=False, blind=False):
    mix, fret, good = material
    where = "cuda"
    notes = mix.notes
    target = (notes["string"] * FRETS + fret.to(where))
    torch.manual_seed(fold)
    net = Ear(not deaf, drop=drop, told=not blind).to(where)
    if not deaf and not fresh:  # the string network has heard the same clips
        old = torch.load(Path(data.__file__).with_name("weights") / "fast48" / f"fold{fold}.pt", map_location="cpu")
        net.load_state_dict({k: v for k, v in old.items() if k.split(".")[0] in ("conv", "a", "m")}, strict=False)
    weight = mix.weights(fold) * good.numpy()
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=0.02, fused=True)
    speed = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps, pct_start=0.1)
    if even:
        weight = evenly(weight, mix.notes["midi"].cpu().numpy(), (fret == 0).numpy())
    draws = torch.from_numpy(np.random.default_rng(fold).choice(mix.size, (steps, size), p=weight / weight.sum())).to(where)
    net.train()
    for rows in draws:
        with torch.autocast(where, torch.bfloat16):
            out = net(*batch(notes, rows))
        loss = nn.functional.cross_entropy(out.flatten(1).float(), target[rows])
        if smooth:  # towards everything possible
            can = out.flatten(1) > -9e3
            loss = (1 - smooth) * loss - smooth * (torch.log_softmax(out.flatten(1).float(), 1) * can).sum(1).div(can.sum(1)).mean()
        best.zero_grad()
        loss.backward()
        best.step()
        speed.step()
    into = RUNS / name
    into.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}, into / f"fold{fold}.pt")
    for source in ("songs", "new"):
        first = mix.at[source][0]
        d = mix.known[source]
        rows = first + np.flatnonzero(np.array([data.fold(a) for a in d["artist"]]) == fold)
        rows = torch.from_numpy(rows)[good[rows]]
        np.savez(into / f"{source}.fold{fold}.npz", rows=rows - first, fret=fret[rows], string=notes["string"][rows].cpu(), pitch=notes["midi"][rows].cpu(),
                 said=says(net, notes, rows.to(where)).numpy().astype(np.float16), song=d["song"][(rows - first).numpy()])
    print(name, fold, "loss", round(loss.item(), 3), flush=True)


def above(said, right):
    """how often one that is right gets more than one that isn't"""
    rank = np.argsort(np.argsort(said, kind="stable")) + 1.
    n, m = right.sum(), (~right).sum()
    return (rank[right].sum() - n * (n + 1) / 2) / (n * m)


def score(name, deaf="habit"):
    def read(run):
        parts = [np.load(RUNS / run / f"{s}.fold{k}.npz") for k in range(data.FOLDS) for s in ("songs", "new")]
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    a, h = read(name), read(deaf)
    p, q, every = a["said"].astype(np.float32), h["said"].astype(np.float32), np.arange(len(a["fret"]))
    for run, x in ((deaf, q), (name, p)):
        flat = x.reshape(len(x), -1)
        print(f"{run:10s} string and fret {100 * (flat.argmax(1) == a['string'] * FRETS + a['fret']).mean():.1f}%, string "
              f"{100 * (np.exp(x).sum(2).argmax(1) == a['string']).mean():.1f}%, open string right by "
              f"{abs((np.exp(x).sum(1) * np.arange(FRETS)).sum(1) - a['fret']).mean():.2f} frets, loss {-x[every, a['string'], a['fret']].mean():.3f}")
    can = possible(torch.from_numpy(a["pitch"])).numpy()
    print(f"           {name} where the string could be: string {100 * np.where(can, np.exp(p), 0).sum(2).argmax(1).__eq__(a['string']).mean():.1f}%")
    odds = lambda x: np.log(np.exp(x[:, :, 0]).sum(1) + 1e-6) - np.log(np.exp(x[:, :, 1:]).sum((1, 2)) + 1e-6)
    more, is_open = odds(p) - odds(q), a["fret"] == 0
    by = [(above(more[k], is_open[k]), min(is_open[k].sum(), (~is_open[k]).sum()), pitch) for pitch in np.unique(a["pitch"])
          if min((k := a["pitch"] == pitch)[is_open].sum(), k[~is_open].sum()) >= 30]
    print(f"open or pressed, among notes of one pitch: {100 * np.average([x for x, _, _ in by], weights=[n for _, n, _ in by]):.1f}% (a coin: 50)",
          {int(pitch): round(100 * x) for x, _, pitch in by})


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name", nargs="+", help="NAME, or NAME:steps=1500,drop=.4,...; several learn one after the other")
    ask.add_argument("--fold", type=int)
    ask.add_argument("--score", action="store_true")
    a = ask.parse_args()
    torch.set_float32_matmul_precision("high")
    if a.score:
        for name in a.name:
            score(name)
        return
    material = clips()
    material[0].notes = {k: v.cuda() for k, v in material[0].notes.items() if k != "fret"}
    for one in a.name:
        name, _, how = one.partition(":")
        learn(name, a.fold, material, **{k: float(v) if "." in v or "e" in v else int(v) for k, v in (x.split("=") for x in how.split(",") if x)})


if __name__ == "__main__":
    main()
