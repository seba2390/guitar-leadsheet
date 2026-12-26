"""Joint attack, string and sustain prediction on fixed pitch maps, without chooser features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing as mp
import re
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import catalog, recordings, run, score, tabs
from benchmark.admission.isolated import who
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch
from models.common.folds import FOLDS, fold
from .probes import augmented
from .replay import ROOT, others
from .stems import clock

RATE, LENGTH = 25, 64


def field(net, band, alone):
    n = min(len(x["frame"]) // step for x, step in zip((net, band, *alone), (4, 2, 4, 2)))
    channels = []
    for source, step in zip((net, band, *alone), (4, 2, 4, 2)):
        for key in ("onset", "frame", "onset2"):
            if key in source:
                channels.append(source[key][:n * step].reshape(n, step, 88).max(1))
    return np.stack(channels, axis=2)


def chunks(song):
    if song.split != "train" or not recordings.audio_of(song.id):
        raise ValueError("Expected an admitted train lesson")
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return None
    main = tabs.main_guitar(tab)
    root = run.folder(song.id)
    cents = int((root / "cents.txt").read_text())
    sub = clock(root, cents)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    net = features.guitar_notes(sub / "guitar.wav", sub)["all"]
    band = features.whole_band(sub / "guitar.wav", sub)
    alone = features.by_itself(sub / "alone.wav", sub)
    x = field(net, band, alone)
    # Require a whole window inside one passage, including both edge margins.
    starts = np.arange(0, len(x) - LENGTH + 1, LENGTH // 2)
    starts = starts[run.taught(tab, fit, starts / (RATE * speed), LENGTH / (RATE * speed))]
    if not len(starts):
        return None
    raw, _ = chooser.heard_by_all(net, band, None)
    notes = [dict(n, start=n["start"] / speed) for n in augmented(raw, alone)]
    valid = run.taught(tab, fit, [n["start"] for n in notes])
    notes = [n for ok, n in zip(valid, notes) if ok]
    target = np.full((len(x), 88, 3), -1, np.int8)

    def cell(note):
        return min(len(x) - 1, int(note["start"] * speed * RATE)), note["pitch"] - 21

    # The classes are match outcomes, not a binary guitar-vs-noise target.
    for n in notes:
        target[cell(n)][0] = 0
    for _, n in score.match(fit, others(tab), notes):
        target[cell(n)][0] = 1
    for ref, n in score.match(fit, main.notes, notes):
        target[cell(n)] = 2, ref.string, int(fit(ref.end) - fit(ref.start) >= .3)
    ix = starts[:, None] + np.arange(LENGTH)
    return fold(song.artist), x[ix].astype(np.float16), target[ix]


class Field(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(11, 32, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.BatchNorm2d(32), nn.SiLU(), nn.Conv2d(32, 32, 3, dilation=d, padding=d))
            for d in ((1, 1), (2, 5), (4, 12), (2, 7), (1, 1)))
        self.last = nn.Sequential(nn.BatchNorm2d(32), nn.SiLU(), nn.Conv2d(32, 11, 1))

    def forward(self, x):
        pitch_axis = torch.linspace(-1, 1, 88, device=x.device).expand(*x.shape[:3])
        h = self.first(torch.cat((x, pitch_axis[..., None]), -1).permute(0, 3, 1, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.last(h).permute(0, 2, 3, 1)


def train(x, y, folds, k, seed, steps):
    torch.manual_seed(seed)
    rows = torch.as_tensor(np.flatnonzero(folds != k), device="cuda")
    model = Field().to("cuda", memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, .003, total_steps=steps)
    for _ in range(steps):
        i = rows[torch.randint(len(rows), (24,), device="cuda")]
        labels = y[i].long()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(x[i].float())
            loss = 0.
            for j, (a, b, weight) in enumerate(((0, 3, 1.), (3, 9, .25), (9, 11, .15))):
                z = labels[..., j]
                err = F.cross_entropy(logits[..., a:b].reshape(-1, b - a), z.flatten(), ignore_index=-1, reduction="sum")
                loss = loss + weight * err / (z >= 0).sum().clamp(min=1)
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


@lru_cache(maxsize=1)
def load(path):
    model = Field()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(mode, song, net, band, alone):
    match = re.fullmatch(r"(?:field|rank|neck)(\d+)", mode)
    if not match:
        raise ValueError(mode)
    model = load(ROOT / f"field{match[1]}" / f"{fold(song.artist)}.pt")
    x = torch.from_numpy(field(net, band, alone))
    return model(x[None])[0]


def propose(out, raw, alone, expand):
    chance = out[:, :, :3].softmax(-1).numpy()
    more = augmented(raw, alone) if expand else raw
    original = {id(n) for n in raw}
    result = []
    for n in more:
        i = min(len(out) - 1, int(n["start"] * RATE))
        _, rival, main = chance[i, n["pitch"] - 21]
        q = main + .25 * rival
        if id(n) in original:
            q = (q + n["conf"]) / 2
        result.append(dict(n, conf=float(q)))
    return result


def frets(out, notes, costs):
    start = [min(len(out) - 1, int(n["start"] * RATE)) for n in notes]
    keys = [n["pitch"] - 21 for n in notes]
    likelihood = out[start, keys, 3:9].log_softmax(-1).numpy()
    return costs - .5 * likelihood


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    songs = catalog.lessons()
    if len(songs) != 143 or len({who(s.artist) for s in songs}) != len({(who(s.artist), fold(s.artist)) for s in songs}):
        raise ValueError("Unexpected roster or artist crossing folds")
    dest = ROOT / f"field{args.seed}"
    dest.mkdir()
    start = perf_counter()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        data = [v for v in pool.map(chunks, songs) if v is not None]
    folds = np.concatenate([np.full(len(x), k) for k, x, _ in data])
    x = torch.from_numpy(np.concatenate([x for _, x, _ in data])).cuda()
    y = torch.from_numpy(np.concatenate([y for _, _, y in data])).cuda()
    print("lessons, chunks, preparation seconds", len(data), len(x), perf_counter() - start)
    for k in range(FOLDS):
        start = perf_counter()
        model = train(x, y, folds, k, args.seed, 600)
        torch.save(model.state_dict(), dest / f"{k}.pt")
        print(k, "training chunks, seconds, peak MiB", sum(folds != k), perf_counter() - start,
              torch.cuda.max_memory_allocated() / 2**20)
