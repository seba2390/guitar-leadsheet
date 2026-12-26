"""Dense attack and sustain maps directly from stereo mixtures. No proposal inputs."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from benchmark import run, score, tabs
from experiments.attacks.replay import panel, others, window
from experiments.attribution.audio import paths, read, roster
from experiments.attribution.replay import ROOT
from leadsheet.sound import pitch
from models.common.folds import fold, FOLDS
from .practice import FOLDER, HOP, RATE, FPS, PITCH, KEYS, SECONDS, down

LENGTH = FPS * SECONDS
CROP = 100
FFT = 2048


def events(rows):
    y = np.zeros((2, LENGTH, KEYS), np.float32)
    for start, end, midi, *_ in rows:
        key = round(midi) - PITCH
        if not 0 <= key < KEYS:
            continue
        a, b = round(start * FPS), round(end * FPS)
        y[0, max(0, a-1):a+2, key] = 1
        y[1, a:max(a+1, b), key] = 1
    return y


def device(x):
    return torch.as_tensor(np.asarray(x), device="cuda", dtype=torch.float32)


def sources(songs, k, tags):
    x, y, band = [], [], []
    for tag in tags:
        for path in sorted((FOLDER / tag).glob("*.npz")):
            with np.load(path) as a:
                x.append(a["sound"])
                y.append(events(a["rows"]))
    for s in songs:
        if fold(s.artist) != k:
            with np.load(FOLDER / (s.id + ".npz")) as a:
                assert a["fold"] == fold(s.artist)
                band.extend(a["sound"])
    return device(x), device(y), device(band)


def uniform(shape):
    return torch.rand(shape, device="cuda")


def pick(n, size):
    return torch.randint(n, (size,), device="cuda")


def norm(x):
    return x / x.square().mean((-1, -2), keepdim=True).clamp_min(1.e-8).sqrt()


def crop(x, idx, t):
    ix = t[:, None] * HOP + torch.arange(HOP*CROP, device=x.device)
    return x[idx[:, None], ..., ix].reshape(len(idx), -1, 1 if x.ndim == 2 else 2).transpose(1, 2)


def mix(data, batch, backing):
    x, y, band = data
    shape = batch, 1, 1
    def player():
        idx, t = pick(len(x), batch), pick(LENGTH-CROP+1, batch)
        a = norm(crop(x, idx, t))
        pan = (uniform(shape) - .5) * 1.4
        labels = y[idx[:, None], :, t[:, None] + torch.arange(CROP, device=x.device)]
        return a * torch.cat([1+pan, 1-pan], 1), labels.transpose(1, 2)
    a, target = player()
    b, distractor = player()
    second = uniform(shape) < .35
    noise = norm(crop(band, pick(len(band), batch), pick(LENGTH-CROP+1, batch)))
    include = (uniform(shape) < .85) & backing
    sound = a + b * second * (.2 + .75 * uniform(shape)) + noise * include * 10**(uniform(shape)-.5)
    # Learn insertion times. Downweight unknown background and mask simultaneous unisons.
    collision = (distractor.sum(1) > 0) & (target.sum(1) > 0) & second
    weight = (~collision[:, None]) * torch.where(include[:, None] & (target == 0), .35, 1.)
    return sound, target, weight


def filters(cents, device):
    keys = torch.arange(PITCH, PITCH + KEYS, device=device) + cents/100
    harmonics = torch.tensor([.5, 1, 2, 3, 4, 5, 6, 8], device=device)
    at = (440 * FFT / RATE) * 2**((keys - 69) / 12) * harmonics[:, None]
    span = (.033 * at).clamp_min(1.7)
    return torch.stack((at-span, at, at+span), 0).round().long().clamp(0, FFT//2)


def features(x, ix):
    batch, _, samples = x.shape
    z = torch.stft(norm(x).flatten(0, 1), FFT, HOP, 1536, torch.hann_window(1536, device=x.device),
                   return_complex=True).abs().transpose(1, 2)[:, :-1]
    mag = z.index_select(2, ix.flatten()).view(batch, 2, samples//HOP, 3, 8, KEYS)
    energy = torch.log1p(mag.mean(1))
    pan = (mag[:, 0, :, 1] - mag[:, 1, :, 1]) / (1 + mag[:, :, :, 1].sum(1))
    return torch.cat([energy.flatten(2, 3), pan], 2).transpose(1, 2)


class Block(nn.Module):
    def __init__(self, t, p):
        super().__init__()
        self.layer = nn.Sequential(nn.Conv2d(48, 48, 3, dilation=(t, p), padding=(t, p), bias=False),
                                   nn.BatchNorm2d(48), nn.SiLU(),
                                   nn.Conv2d(48, 48, 1, bias=False), nn.BatchNorm2d(48))

    def forward(self, x):
        return F.silu(x + self.layer(x))


def model():
    return nn.Sequential(nn.BatchNorm2d(32), nn.Conv2d(32, 48, 1),
                         *(Block(t, p) for t, p in ((1, 1), (2, 1), (1, 7), (4, 12), (1, 1))),
                         nn.Conv2d(48, 2, 1)).cuda().to(memory_format=torch.channels_last)


def train(songs, k, args):
    data = sources(songs, k, args.tags)
    torch.manual_seed(args.seed + k)
    net = model()
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .003, args.steps, pct_start=.09)
    pos = device([6, 2]).view(1, 2, 1, 1)
    ix = filters(0., "cuda")
    for step in range(args.steps):
        sound, y, weight = mix(data, 24, args.band)
        with torch.autocast("cuda", torch.bfloat16):
            pred = net(features(sound, ix))
            loss = F.binary_cross_entropy_with_logits(pred, y, weight=weight, pos_weight=pos)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step in (0, 99, args.steps - 1):
            print("fold", k, step, round(loss.item(), 5), round(perf_counter()-args.start, 1))
    return net.eval()


@torch.no_grad()
def listen(net, audio, cents):
    ix = filters(cents, "cuda")
    # Keep one second of context on each side.
    size = FPS * 4
    frames = audio.shape[-1] // HOP
    padded = F.pad(audio, (RATE, RATE+size*HOP)).unfold(1, (size+2*FPS)*HOP, size*HOP).transpose(0, 1)
    y = torch.cat([net(features(x, ix)).sigmoid()[:, :, FPS:-FPS] for x in padded.split(24)])
    return y.transpose(0, 1).flatten(1, 2)[:, :frames]


def peaks_of(maps, speed):
    onset, frame = maps
    frames = len(onset)
    peaks = (F.max_pool2d(onset[None], (7, 1), 1, (3, 0))[0] == onset) & (onset > .5)
    end = frame.cpu().numpy() < .4
    notes = []
    for t, p in peaks.nonzero().cpu().numpy():
        off = np.flatnonzero(end[t+2:t+FPS*2, p])
        b = t + 2 + (off[0] if len(off) else FPS*2)
        notes.append(dict(pitch=int(p+PITCH), start=float(t/FPS/speed), end=float(min(frames, b)/FPS/speed)))
    return notes


def decode(net, audio, cents, speed):
    return peaks_of(listen(net, audio, cents), speed)


def measure(tab, fit, notes, raw):
    main = tabs.main_guitar(tab).notes
    est = window(tab, fit, notes)
    own = len(score.match(fit, main, est))
    p = len(score.match(fit, others(tab), est)) / max(1, len(est))
    r = own / len(main)
    before = len(score.match(fit, main, raw))
    after = len(score.match(fit, main, raw + est))
    return np.array([p, r, 2*p*r/max(1e-8, p+r), own/max(1, len(est)), 2*own/(len(main)+len(est)),
                     before/len(main), (after-before)/len(main)])


def inputs(s):
    tab, fit, tight = run.lined_up(s.id)
    if tight < score.TIGHT:
        return
    _, mix, alone, _, cents = paths(s)
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    raw = json.loads((ROOT / "first" / (s.id + ".json")).read_text())["raw"]
    raw = window(tab, fit, [dict(n, start=n["start"]/speed) for n in raw])
    return tab, fit, raw, mix, alone, (cents if speed == 1 else 0), speed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--tags", nargs="+", choices=["made", "mic"], default=["made", "mic"])
    parser.add_argument("--band", action="store_true")
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    args.start = perf_counter()
    torch.backends.cudnn.allow_tf32 = True
    songs = roster()
    target = ROOT / args.tag
    target.mkdir()
    results = {}
    for k in range(FOLDS):
        test = [s for s in (songs if args.all else panel()) if fold(s.artist) == k]
        if not test:
            continue
        net = train(songs, k, args)
        torch.save(net.state_dict(), target / f"{k}.pt")
        for s in test:
            row = inputs(s)
            if row:
                tab, fit, raw, full, alone, cents, speed = row
                results[s.id] = []
                for path in [full, alone]:
                    est = decode(net, device(down(read(path))), cents, speed)
                    results[s.id].append(measure(tab, fit, est, raw).tolist())
        print("cumulative", len(results), np.round(np.mean(list(results.values()), 0)*100, 3))
    (target / "results.json").write_text(json.dumps(results))
    print("seconds", perf_counter()-args.start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
