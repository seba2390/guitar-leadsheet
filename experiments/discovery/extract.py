"""Query-conditioned stereo source mask. Evaluate the reconstructed audio with a frozen listener."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from experiments.attacks.replay import panel
from experiments.attribution.replay import ROOT
from models.common.folds import fold, FOLDS
from .direct import device, uniform, pick, norm, crop, inputs, measure, decode, sources, model
from .practice import RATE, read, roster, down

FFT, STEP = 512, 256
SIZE = 2*RATE


def fft(x):
    stft = torch.stft(x.flatten(0, 1), FFT, STEP, window=torch.hann_window(FFT, device=x.device),
                      return_complex=True)
    return stft.view(len(x), 2, FFT//2+1, -1)


def spectrogram(z):
    mag = z.abs()
    left, right = mag.unbind(1)
    pan = (left-right) / (left+right+.01)
    phase = (z[:, 0]*z[:, 1].conj()).real / (left*right+.01)
    return torch.stack([left.log1p(), right.log1p(), pan, phase], 1)


def query(x):
    z = fft(norm(x)).abs()
    pooled = F.adaptive_avg_pool2d(z.log1p(), (16, 1)).flatten(1)
    return torch.cat([pooled, z.square().mean((2, 3)).sqrt()/12], 1)


def layer(a, b, stride):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Mask(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = layer(4, 16, 1)
        self.second = layer(16, 32, 2)
        self.third = layer(32, 64, 2)
        self.condition = nn.Sequential(nn.Linear(34, 96), nn.SiLU(), nn.Linear(96, 128))
        self.middle = nn.Sequential(layer(64, 64, 1), layer(64, 64, 1))
        self.up = layer(96, 32, 1)
        self.head = nn.Sequential(layer(48, 16, 1), nn.Conv2d(16, 1, 1))

    def forward(self, spec, q):
        x = self.first(spec)
        y = self.second(x)
        gain, bias = self.condition(q)[:, :, None, None].chunk(2, 1)
        z = self.middle(self.third(y) * (1 + gain) + bias)
        z = self.up(torch.cat([y, F.interpolate(z, y.shape[2:])], 1))
        return self.head(torch.cat([x, F.interpolate(z, x.shape[2:])], 1)).float().sigmoid()


def example(data, batch):
    x, _, band = data
    shape = batch, 1, 1

    def player():
        idx = pick(len(x), batch)
        t = pick(6, batch)
        enroll = (t + 1 + pick(5, batch)) % 6
        pan = (uniform(shape) - .5) * 1.5
        lr = torch.cat([1+pan, 1-pan], 1)
        return norm(crop(x, idx, t*100))*lr, norm(crop(x, idx, enroll*100))*lr

    a, q = player()
    b, wrong = player()
    back = norm(crop(band, pick(len(band), batch), pick(501, batch)))
    noisy = norm(crop(band, pick(len(band), batch), pick(501, batch)))
    mixed = a + b * (uniform(shape)<.75) * (.45+uniform(shape)) + back * 10**(uniform(shape)-.5)
    scale = mixed.square().mean((1, 2), keepdim=True).sqrt().clamp_min(.001)
    return fft(mixed/scale), fft(a/scale), query(q + noisy*uniform(shape)*.4), query(wrong)


def train(songs, k, steps):
    data = sources(songs, k, ["made", "mic"])
    torch.manual_seed(131+k)
    net = Mask().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .003, steps, pct_start=.08)
    for i in range(steps):
        z, target, q, _ = example(data, 16)
        with torch.autocast("cuda", torch.bfloat16):
            gain = net(spectrogram(z), q * (uniform((len(q), 1)) > .2))
            loss = (gain*z-target).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        z, target, q, wrong = example(data, 64)
        def snr(y):
            return 10 * torch.log10(target.abs().square().sum() / (target-y).abs().square().sum())
        print("training mixture check dB", [round(v.item(), 3) for v in
              [snr(z), *(snr(net(spectrogram(z), code)*z) for code in (q, wrong, q*0))]])
    return net


def remote(t, centers, size=6):
    # Every enrollment clip has a center at least 8 seconds away.
    distance = np.abs(centers[:, None]-t[None])
    ok = distance >= 8
    return (ok.sum(1) >= size), np.argsort(np.where(ok, distance, np.inf), axis=1)[:, :size]


def queries(song, audio, isolated, centers):
    with np.load(ROOT / "groups" / (song.id + ".npz")) as g, np.load(ROOT / "real" / (song.id + ".npz")) as r:
        if g["token"] != r["token"]:
            raise ValueError("Stale anchors")
        t = r["t"][g["initial"]]
    codes = audio.new_zeros((len(centers), 34))
    valid, ix = remote(t, centers)
    if not valid.any():
        return codes, codes
    sample = torch.tensor(np.rint(t*RATE), device=audio.device).long()
    idx = sample[:, None] + torch.arange(-RATE, RATE, device=audio.device)
    def bank(sound):
        clips = sound[:, idx.clamp(0, sound.size(1)-1)].transpose(0, 1)
        q = query(clips)
        return torch.where(torch.as_tensor(valid, device=q.device)[:, None], q[ix].mean(1), codes)
    return bank(isolated), bank(audio-isolated)


@torch.no_grad()
def extract(net, audio, song, alone):
    padded = F.pad(audio, (RATE, SIZE))
    parts = padded.unfold(1, SIZE, RATE).transpose(0, 1)
    q, rival = queries(song, audio, alone, np.arange(len(parts)))
    out = audio.new_zeros((3, 2, padded.size(1)))
    win = torch.hann_window(FFT, device=audio.device)
    for i in range(0, len(parts), 16):
        batch = parts[i:i+16]
        spec = spectrogram(fft(norm(batch)))
        source = fft(batch)
        for j, code in enumerate((q, rival, q*0)):
            z = net(spec, code[i:i+16]) * source
            y = torch.istft(z.flatten(0, 1), FFT, STEP, window=win, length=SIZE).reshape_as(batch)
            y *= torch.hann_window(SIZE, device=y.device)
            for shift in range(2):
                block = y[shift::2].transpose(0, 1).flatten(1)
                a = (i+shift)*RATE
                out[j, :, a:a+block.shape[1]] += block
    return out[:, :, RATE:RATE+audio.size(1)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--listener", default="studio")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    songs = roster()
    target = ROOT / args.tag
    target.mkdir()
    results = {}
    for k in range(FOLDS):
        test = [s for s in (songs if args.all else panel()) if fold(s.artist) == k]
        if not test:
            continue
        net = train(songs, k, args.steps)
        torch.save(net.state_dict(), target / f"{k}.pt")
        print("trained", k, perf_counter()-start)
        listener = model().eval()
        listener.load_state_dict(torch.load(ROOT / args.listener / f"{k}.pt", weights_only=True))
        for s in test:
            row = inputs(s)
            if row:
                tab, fit, raw, full, alone, cents, speed = row
                streams = extract(net, device(down(read(full))), s, device(down(read(alone))))
                results[s.id] = [measure(tab, fit, decode(listener, x, cents, speed), raw).tolist() for x in streams]
        print("cumulative", len(results), np.round(np.mean(list(results.values()), 0)*100, 3))
    (target / "results.json").write_text(json.dumps(results))
    print("seconds", perf_counter()-start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
