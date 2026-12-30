"""A transcriber of whole bands: every note of every instrument, two voices to a pitch.

The network and its weights are Dettato's (KobiMusic, 2026, https://github.com/kobimusic/dettato, Apache
License 2.0), downloaded once from Hugging Face. It is written out here for listening only, so that nothing
but PyTorch is needed to run it, and its windows overlap by one second instead of six: that takes less than
a third of the time and finds its notes nearly as well.

A log-frequency spectrogram, one layer per harmonic of a note, goes through blocks that mix nearby times and
musically related pitches; attention and a recurrent layer after every fifth look across the whole window.
"""
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import weights

SR = 16000
FPS = 50
HOP = 160                      # of the spectrogram, in samples
WINDOW = 8 * SR                # what it was trained on
STEP = 7 * SR                  # from one window to the next: neighbours share a second
WIDTH, BLOCKS, HEADS = 368, 15, 8
EACH = 5                       # blocks between two looks across the window
DILATIONS = (1, 2, 4, 8)
RELATED = (-2, -1, 1, 2, -12, 12, -19, 19, -24, 24, -28, 28, -31, 31)  # semitones to a pitch's relations
HARMONICS = (0.5, 1, 2, 3, 4, 5, 6, 7)
MAPS = ("onset", "frame", "offset", "onset2", "frame2", "offset2")
URL = "https://huggingface.co/kobimusic/dettato/resolve/a0d1e354d282c4ed458b83b287065587979b053e/model.safetensors"
SHA256 = "696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5"


def weights_path():
    """Where the weights are, or go: LEADSHEET_DETTATO, else torch's own cache."""
    return Path(os.environ.get("LEADSHEET_DETTATO") or weights.folder() / "dettato.safetensors")


def fetch():
    """Downloads the weights unless they are there."""
    return weights.fetch(URL, weights_path(), SHA256)


def available():
    return weights_path().exists()


def _filters(bins, n_fft, lowest):
    """Triangles a third of a semitone apart, but never narrower than two bins of the spectrum."""
    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    center = lowest * 2.0 ** (np.arange(bins) / 36)[:, None]
    half = np.maximum(center * (2 ** (1 / 36) - 2 ** (-1 / 36)), 2 * SR / n_fft) / 2
    x = np.maximum(0, 1 - np.abs(freqs - center) / half)
    return (x / np.maximum(x.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def _build():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Spectrogram(nn.Module):
        def __init__(self):
            super().__init__()
            self.shifts = [round(36 * math.log2(h)) for h in HARMONICS]
            low = min(self.shifts)
            self.register_buffer("fb", torch.from_numpy(_filters(288 + max(self.shifts) - low, 2048, 27.5 * 2 ** (low / 36))), persistent=False)
            self.register_buffer("fb_short", torch.from_numpy(_filters(288, 512, 27.5)), persistent=False)
            for name, n in (("win", 2048), ("win_short", 512)):
                self.register_buffer(name, torch.hann_window(n), persistent=False)

        def bands(self, y, filters, window):
            s = torch.stft(y, len(window), HOP, window=window, center=True, pad_mode="constant", return_complex=True)
            return torch.log(filters @ (s.real ** 2 + s.imag ** 2)[:, :, :y.shape[-1] // HOP] + 1e-5)

        def forward(self, y):
            x, low = self.bands(y, self.fb, self.win), min(self.shifts)
            layers = [x[:, s - low:s - low + 288] for s in self.shifts]
            return torch.stack([*layers, self.bands(y, self.fb_short, self.win_short)], 1).transpose(2, 3)

    class Stem(nn.Module):
        """To 50 frames a second and one lane for each semitone."""
        def __init__(self):
            super().__init__()
            self.inorm, self.n1, self.n2 = nn.BatchNorm2d(len(HARMONICS) + 1), nn.BatchNorm2d(64), nn.BatchNorm2d(64)
            self.c1, self.c2 = nn.Conv2d(len(HARMONICS) + 1, 64, 3, padding=1), nn.Conv2d(64, 64, 3, padding=1)
            self.down, self.n3 = nn.Conv2d(64, WIDTH, 3, stride=(2, 3), padding=1), nn.BatchNorm2d(WIDTH)

        def forward(self, x):
            x = F.gelu(self.n1(self.c1(self.inorm(x))))
            return self.n3(self.down(F.gelu(self.n2(self.c2(x)))))

    class Related(nn.Module):
        """Adds to each lane those of its related pitches."""
        def __init__(self):
            super().__init__()
            self.taps = nn.Parameter(torch.zeros(WIDTH, len(RELATED)))
            self.register_buffer("lanes", torch.stack([torch.diag(torch.ones(88 - abs(o)), o) for o in RELATED]), persistent=False)

        def forward(self, x):
            mix = torch.einsum("ck,kij->cji", self.taps, self.lanes)
            return (x.transpose(0, 1).flatten(1, 2) @ mix).view(x.shape[1], x.shape[0], *x.shape[2:]).transpose(0, 1)

    class Block(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.pmix, self.norm = Related(), nn.BatchNorm2d(WIDTH)
            self.dw_t = nn.Conv2d(WIDTH, WIDTH, (7, 1), padding=(3 * dilation, 0), dilation=(dilation, 1), groups=WIDTH)
            self.pw1, self.pw2 = nn.Conv2d(WIDTH, 2 * WIDTH, 1), nn.Conv2d(2 * WIDTH, WIDTH, 1)
            self.gamma = nn.Parameter(torch.zeros(WIDTH))

        def forward(self, x):
            y = self.dw_t(x)
            return x + self.pw2(F.gelu(self.pw1(self.norm(y + self.pmix(y))))) * self.gamma[:, None, None]

    class Attention(nn.Module):
        """Across the lanes of a frame, or the frames of a lane."""
        def __init__(self, over_time):
            super().__init__()
            self.over_time = over_time
            self.ln, self.qkv, self.out = nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3 * WIDTH), nn.Linear(WIDTH, WIDTH)
            self.gamma = nn.Parameter(torch.zeros(WIDTH))
            if not over_time:
                self.rel_bias = nn.Parameter(torch.zeros(HEADS, 255))
                self.register_buffer("apart", torch.arange(88)[None] - torch.arange(88)[:, None] + 127, persistent=False)

        @staticmethod
        def turned(x):
            """Rotary positions."""
            half = x.shape[-1] // 2
            angle = torch.arange(x.shape[-2], device=x.device)[:, None] / 10000 ** (torch.arange(half, device=x.device) / half)
            a, b = x[..., :half], x[..., half:]
            return torch.cat((a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()), -1)

        def forward(self, x):
            s = x.permute(0, 3, 2, 1) if self.over_time else x.permute(0, 2, 3, 1)
            many, few, n, _ = s.shape
            q, k, v = self.qkv(self.ln(s)).view(many * few, n, 3, HEADS, -1).permute(2, 0, 3, 1, 4)
            if self.over_time:
                y = F.scaled_dot_product_attention(self.turned(q), self.turned(k), v)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=self.rel_bias[:, self.apart][None])
            y = self.out(y.transpose(1, 2).reshape(many, few, n, WIDTH)) * self.gamma
            return x + (y.permute(0, 3, 2, 1) if self.over_time else y.permute(0, 3, 1, 2))

    class Recurrent(nn.Module):
        """Along each lane, both ways."""
        def __init__(self):
            super().__init__()
            self.ln, self.gru = nn.LayerNorm(WIDTH), nn.GRU(WIDTH, 192, batch_first=True, bidirectional=True)
            self.out = nn.Linear(384, WIDTH)

        def forward(self, x):
            s = x.permute(0, 3, 2, 1)
            return x + self.out(self.gru(self.ln(s).flatten(0, 1))[0]).view(s.shape).permute(0, 3, 2, 1)

    class Dettato(nn.Module):
        def __init__(self):
            super().__init__()
            self.front, self.stem, self.layers = Spectrogram(), Stem(), nn.ModuleList()
            for i in range(BLOCKS):
                self.layers.append(Block(DILATIONS[i % len(DILATIONS)]))
                if (i + 1) % EACH == 0:
                    self.layers.extend((Attention(False), Attention(True), Recurrent()))
            self.down = nn.Conv2d(WIDTH, WIDTH, (3, 1), stride=(2, 1), padding=(1, 0), groups=WIDTH)
            self.up_norm, self.refine = nn.BatchNorm2d(WIDTH), nn.ModuleList(Block(1) for _ in range(2))
            self.head = nn.Conv2d(WIDTH, len(MAPS), 1)

        def forward(self, y):
            x = self.front(y)
            with torch.autocast(y.device.type, torch.bfloat16, enabled=y.device.type == "cuda"):  # half the time, the same notes
                return torch.sigmoid(self.head(self.hidden(x)).float())

        def hidden(self, x):
            fine = self.stem(x)[:, :, :, :88]
            x = self.down(fine)
            for layer in self.layers:
                x = layer(x)
            x = self.up_norm(x.repeat_interleave(2, 2)[:, :, :fine.shape[2]] + fine)
            for layer in self.refine:
                x = layer(x)
            return x

    return Dettato()


@lru_cache(maxsize=1)
def _model(device):
    from safetensors.torch import load_file
    net = _build()
    net.load_state_dict(load_file(fetch()))
    return net.to(device).eval()


def predict(audio_path, device=None, batch=None):
    """What it hears in a recording: `MAPS`, each frames (50 a second) x 88 notes from A0. Where windows
    overlap they are averaged, each counting less towards its ends."""
    import librosa
    import torch

    from ..device import anywhere
    y, _ = librosa.load(str(audio_path), sr=SR, mono=True)
    each = SR // FPS
    frames, long = -(-len(y) // each), WINDOW // each
    starts = np.arange(0, len(y) + WINDOW // 2, STEP) - WINDOW // 2
    y = np.concatenate([np.zeros(WINDOW // 2, np.float32), y, np.zeros(2 * WINDOW, np.float32)])
    taper = np.hanning(long + 2)[1:-1].astype(np.float32)

    @torch.inference_mode()
    def hear(device):
        total, weight = np.zeros((len(MAPS), frames, 88), np.float32), np.full(frames, 1e-6, np.float32)
        net, many = _model(device), batch or (16 if device == "cuda" else 4)
        for i in range(0, len(starts), many):
            some = starts[i:i + many]
            x = np.stack([y[s + WINDOW // 2:s + WINDOW // 2 + WINDOW] for s in some])
            for s, heard in zip(some, net(torch.from_numpy(x).to(device)).cpu().numpy()):
                a = s // each
                lo, hi = max(a, 0), min(a + long, frames)
                if hi > lo:
                    total[:, lo:hi] += heard[:, lo - a:hi - a] * taper[lo - a:hi - a, None]
                    weight[lo:hi] += taper[lo - a:hi - a]
        return total / weight[:, None]
    return dict(zip(MAPS, anywhere(hear, device)))  # it is the first that a Mac with little memory has no room for


def _between(x, t, k):
    """Where between the frames a peak at frame t of note k really is (-0.5 .. 0.5)."""
    here, before, after = x[t, k], x[max(t - 1, 0), k], x[min(t + 1, len(x) - 1), k]
    down = 2 * (here - min(before, after))
    return float(np.clip((after - before) / down, -0.5, 0.5)) if down > 1e-6 else 0.0


def _peaks(x, threshold):
    around = np.pad(x, ((1, 1), (0, 0)), constant_values=-1.0)
    return (x >= threshold) & (x > around[:-2]) & (x >= around[2:])


def notes(heard, onset_threshold=0.25, offset_threshold=0.3, frame_threshold=0.4, near=3):
    """Notes from the network's output, both voices as one: [{"start", "end", "pitch", "amp"}], by start.
    "amp" is how sure it is. Of two starts within `near` frames the surer one counts."""
    onset, frame, offset = np.maximum(heard["onset"], heard["onset2"]), heard["frame"], heard["offset"]
    begins, stops = _peaks(onset, onset_threshold), _peaks(offset, offset_threshold)
    quiet = frame < frame_threshold
    quiet[:-1] &= quiet[1:].copy()
    n, out = len(onset), []
    for k in np.flatnonzero(begins.any(0)):
        at = np.flatnonzero(begins[:, k])
        keep = np.ones(len(at), bool)
        for i in np.argsort(-onset[at, k]):
            if keep[i]:
                close = np.abs(at - at[i]) <= near
                close[i] = False
                keep &= ~close
        at = at[keep]
        offs, silent = np.append(np.flatnonzero(stops[:, k]), n), np.append(np.flatnonzero(quiet[:, k]), n)
        for a, again in zip(at, np.append(at[1:], n)):
            start = a + _between(onset, a, k)
            off, still = offs[np.searchsorted(offs[:-1], a + 2)], silent[np.searchsorted(silent[:-1], a + 1)]
            if off < n and off <= min(still, again):
                end = off + _between(offset, off, k)
            elif still <= again:
                end = still - 0.5
            else:
                end = again + (_between(onset, again, k) if again < n else 0.0)
            out.append({"start": max(start, 0.0) / FPS, "end": max(end, start + 1) / FPS, "pitch": int(k) + 21,
                        "amp": float(onset[a, k])})
    return sorted(out, key=lambda x: (x["start"], x["pitch"]))
