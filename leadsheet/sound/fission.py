"""Stem Fission v1-Small (Meta, https://github.com/facebookresearch/stem-fission, https://arxiv.org/abs/2612.27694): a recording's
voice, drums, bass and all the rest. An audio encoder describes 8 seconds of sound, and with that a transformer over time and
frequency weighs each point of their spectrogram for each of the four. Only what this one model needs is here.

The networks are Copyright (c) Meta Platforms, Inc. and affiliates, under the MIT license:

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files
(the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE."""
import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import nn

from .. import weights

SOURCES = ("drums", "bass", "other", "vocals")
RATE, LENGTH = 44100, 8 * 44100  # it hears stretches of 8 seconds
SHIFT = 7 * RATE  # from one to the next; the authors take 4, with which the notes come out no better (experiments/fission)
WINDOW, HOP, FREQS = 2048, 441, 1025
LAYERS, FEATURES = 25, 1024  # of the encoder's, that the separator is told
DIM, HEAD, BANDS, NARROW = 384, 64, 128, 128
STRIDES = (1, 2, 4, 8, 8, 4, 2, 1)
AT_ONCE = 100  # frames of the 801 in a stretch, where the spectrum is read and written
URL = "https://huggingface.co/facebook/stem-fission/resolve/42d524af9997186360cc6a5dcc227c6100ac178a/"
FILES = {"stem-fission-v1-Small-encoder-da2aaa09.pt": "da2aaa09c546e89a4cb7329797e0dc8c7430befb42652e62fe184f6b71b3ceee",
         "stem-fission-v1-Small-separator-967e9642.pt": "967e9642af28005e741453542be00846cccb0dbd58bff67c0164514f60ebcef3"}


def fetch():
    """The files of the two networks."""
    return [weights.fetch(URL + name, weights.folder() / name, sha256) for name, sha256 in FILES.items()]


def turned(x, angles):
    """Rotates each pair of neighbouring channels of x [..., places, channels] by its place's angle."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * angles).flatten(-2).type_as(x)


def angles(x):
    return torch.polar(torch.ones_like(x), x)


# ---- what is heard
class EncoderBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.attention_norm, self.feed_forward_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.attention_out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.feed_forward_in, self.feed_forward_out = nn.Linear(dim, 8 * dim), nn.Linear(4 * dim, dim)

    def forward(self, x, rotary):
        q, k, v = self.qkv(self.attention_norm(x)).unflatten(-1, (3, 16, -1)).permute(2, 0, 3, 1, 4)
        heard = F.scaled_dot_product_attention(turned(q, rotary), turned(k, rotary), v)
        x = x + self.attention_out(heard.transpose(1, 2).flatten(-2))
        gate, value = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(F.silu(gate) * value)


class Encoder(nn.Module):
    """What each of its layers makes of the sound, at the separator's frame rate. A step is 4 frames, of 8 patches of 16 mel bands."""
    RATE, WINDOW, HOP, MELS, DIM = 24000, 1024, 240, 128, 1024

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv2d(1, self.DIM, (4, 16), stride=(4, 16))
        self.patch_norm, self.norm = nn.LayerNorm(self.DIM), nn.LayerNorm(self.DIM)
        self.blocks = nn.ModuleList(EncoderBlock(self.DIM) for _ in range(LAYERS - 1))

    def mel(self, y):
        from torchaudio.functional import melscale_fbanks
        edge = (self.WINDOW - self.HOP) // 2
        spectrum = torch.stft(F.pad(y, (edge, edge), mode="reflect"), self.WINDOW, self.HOP, center=False, return_complex=True,
                              window=torch.hann_window(self.WINDOW, device=y.device))
        size = torch.view_as_real(spectrum).square().sum(-1).add(1e-9).sqrt()
        with y.device:
            bands = melscale_fbanks(self.WINDOW // 2 + 1, 0.0, self.RATE / 2, self.MELS, self.RATE, "slaney", "slaney")
        return ((size.transpose(1, 2) @ bands).clamp(min=1e-5).log() + 4.089994845986366) / 2.0242277159094813

    def forward(self, y):
        """y [songs, 2, samples] -> [songs, frames, LAYERS, FEATURES]"""
        from torchaudio.functional import resample
        step, frames = 4 * self.HOP, math.ceil(y.shape[-1] / HOP)
        one = resample(y.mean(1), RATE, self.RATE)
        one = F.pad(one, (0, max(0, step - one.shape[-1])))
        x = self.patch_embedding(self.mel(one).to(self.norm.weight.dtype)[:, None]).permute(0, 2, 3, 1)
        steps, patches = x.shape[1:3]
        turns = torch.pi * 2 ** torch.linspace(0, math.log2(112), self.DIM // 16 // 4, device=x.device)
        across = [torch.linspace(-1, 1, n, device=x.device)[..., None] * turns for n in (steps, patches)]
        rotary = angles(torch.cat(torch.broadcast_tensors(across[0][:, None], across[1][None]), -1).flatten(0, 1))
        pooled = lambda x: x.unflatten(-1, (FEATURES // patches, -1)).mean(-1).unflatten(1, (-1, patches)).flatten(-2)
        x = self.patch_norm(x.flatten(1, 2))
        told = [pooled(x)]
        for i, block in enumerate(self.blocks):
            x = block(x, rotary)
            told.append(pooled(self.norm(x) if i == LAYERS - 2 else x))
        told = torch.stack(told, 2)
        place = ((torch.arange(frames, device=y.device) * (HOP / RATE) * self.RATE - (step - 1) / 2) / step).clamp(0, steps - 1)
        left = place.long()
        between = torch.lerp(told[:, left], told[:, (left + 1).clamp(max=steps - 1)], (place - left).to(told.dtype)[:, None, None])
        return F.layer_norm(between, (FEATURES,))


# ---- what belongs to whom
def rms(dim, eps=1e-24):
    return nn.RMSNorm(dim, eps=eps)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        heads = DIM // HEAD
        self.norm, self.gate = rms(DIM), nn.Linear(DIM, heads)
        self.qkv, self.out = nn.Linear(DIM, 3 * DIM, bias=False), nn.Linear(DIM, DIM, bias=False)
        self.value_gain = nn.Parameter(torch.zeros(heads, 1, 1))

    def forward(self, x, rotary):
        x = self.norm(x)
        q, k, v = self.qkv(x).unflatten(-1, (3, -1, HEAD)).permute(2, 0, 3, 1, 4)
        heard = F.scaled_dot_product_attention(turned(q, rotary), turned(k, rotary), v) + self.value_gain * v
        return self.out((heard.transpose(1, 2) * self.gate(x).sigmoid()[..., None]).flatten(-2))


class GatedConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm_in, self.norm_out = rms(DIM), rms(DIM)
        self.proj_in, self.proj_out = nn.Linear(DIM, 2 * DIM), nn.Linear(DIM, DIM)
        self.conv = nn.Conv1d(DIM, DIM, 9, padding=4, groups=DIM)

    def forward(self, x):
        x = F.glu(self.proj_in(self.norm_in(x)), dim=-1)
        return self.proj_out(F.silu(self.norm_out(self.conv(x.transpose(1, 2)).transpose(1, 2))))


class Block(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.attention, self.conv, self.norm = Attention(), GatedConv() if conv else None, rms(DIM)
        self.feed_forward = nn.Sequential(rms(DIM), nn.Linear(DIM, 4 * DIM), nn.GELU(), nn.Linear(4 * DIM, DIM))

    def forward(self, x, rotary):
        x = x + self.attention(x, rotary)
        if self.conv is not None:
            x = x + self.conv(x)
        return self.norm(x + self.feed_forward(x))


class Layer(nn.Module):
    """Along time, then across the bands."""

    def __init__(self):
        super().__init__()
        self.time, self.band = Block(True), Block(False)

    def forward(self, x, along, across):
        songs, frames, bands, _ = x.shape
        x = self.time(x.transpose(1, 2).flatten(0, 1), along).unflatten(0, (songs, bands)).transpose(1, 2)
        return self.band(x.flatten(0, 1), across).unflatten(0, (songs, frames))


class Downsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(DIM, DIM, 5, stride=2, padding=2, groups=DIM)
        self.proj, self.norm = nn.Linear(DIM, DIM), rms(DIM)

    def forward(self, x):
        songs, _, bands, _ = x.shape
        x = self.conv(x.permute(0, 2, 3, 1).flatten(0, 1)).transpose(1, 2)
        return F.silu(self.norm(self.proj(x))).unflatten(0, (songs, bands)).transpose(1, 2)


class Upsample(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(DIM, DIM)

    def forward(self, x, skip):
        after = torch.cat((x[:, 1:], x[:, -1:]), 1)
        return torch.stack((x, (x + after) / 2), 2).flatten(1, 2)[:, :skip.shape[1]] + self.proj(skip)


class SpectralAttention(nn.Module):
    def __init__(self, queries, keys, heads=4):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(heads, queries, NARROW // heads))
        self.bias = nn.Parameter(torch.zeros(heads, queries, keys))
        self.norm, self.feed_forward_norm = rms(NARROW, 1e-6), rms(NARROW, 1e-6)
        self.key_value, self.out = nn.Linear(NARROW, 2 * NARROW, bias=False), nn.Linear(NARROW, NARROW, bias=False)
        self.feed_forward_in, self.feed_forward_out = nn.Linear(NARROW, 4 * NARROW), nn.Linear(2 * NARROW, NARROW)

    def forward(self, x):
        """Each frame by itself, so a few at a time give the same, with far less memory."""
        return torch.cat([self.some(part) for part in x.split(AT_ONCE, 1)], 1)

    def some(self, x):
        songs, frames = x.shape[:2]
        k, v = self.key_value(self.norm(x)).flatten(0, 1).unflatten(-1, (len(self.queries), 2, -1)).permute(3, 0, 2, 1, 4)
        x = F.scaled_dot_product_attention(self.queries.expand(songs * frames, -1, -1, -1), k, v, attn_mask=self.bias)
        x = self.out(x.transpose(1, 2).flatten(-2)).unflatten(0, (songs, frames))
        value, gate = self.feed_forward_in(self.feed_forward_norm(x)).chunk(2, dim=-1)
        return x + self.feed_forward_out(value * F.silu(gate))


class SpectralEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in, self.norm_in = nn.Conv2d(4, NARROW, 3, padding=1), rms(NARROW, 1e-6)
        self.attention = SpectralAttention(BANDS, FREQS)
        self.conv_out, self.norm_out = nn.Conv2d(NARROW, DIM, 3, padding=1), rms(DIM, 1e-6)

    def forward(self, x):
        x = self.attention(self.norm_in(self.conv_in(x).permute(0, 2, 3, 1)))
        return self.norm_out(self.conv_out(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))


class SpectralDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in, self.conv_out = nn.Conv2d(DIM, NARROW, 3, padding=1), nn.Conv2d(NARROW, 4 * len(SOURCES), 3, padding=1)
        self.attention = SpectralAttention(FREQS, BANDS)

    def forward(self, x):
        return self.conv_out(self.attention(self.conv_in(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)).permute(0, 3, 1, 2))


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_weight, self.layer_bias = nn.Parameter(torch.zeros(LAYERS, FEATURES)), nn.Parameter(torch.zeros(FEATURES))
        self.proj_in, self.proj_out = nn.Linear(FEATURES, DIM), nn.Linear(DIM, DIM)
        self.conv = nn.Conv1d(DIM, DIM, 3, padding=1, groups=DIM)

    def forward(self, told):
        x = self.proj_out(F.gelu(self.proj_in((told * self.layer_weight).sum(2) + self.layer_bias)))
        return self.conv(x.transpose(1, 2)).transpose(1, 2)[:, :, None]


class Separator(nn.Module):
    def __init__(self):
        super().__init__()
        levels = int(math.log2(max(STRIDES)))
        self.encoder, self.decoder = SpectralEncoder(), SpectralDecoder()
        self.adapters = nn.ModuleList(Adapter() for _ in range(len(STRIDES) + 1))
        self.layers = nn.ModuleList(Layer() for _ in STRIDES)
        self.downsample = nn.ModuleList(Downsample() for _ in range(levels))
        self.upsample = nn.ModuleList(Upsample() for _ in range(levels))

    def forward(self, y, told):
        """y [songs, 2, samples] and what the encoder says of it, which may end before it -> [songs, SOURCES, 2, samples]"""
        songs, window = len(y), torch.hann_window(WINDOW, device=y.device)
        heard = torch.stft(y.flatten(0, 1), WINDOW, HOP, window=window, return_complex=True).transpose(1, 2).unflatten(0, (songs, 2))
        told = [adapter(told[:, ::stride]) for adapter, stride in zip(self.adapters, (1, *STRIDES))]
        x = torch.view_as_real(heard).movedim(-1, 2).flatten(1, 2)  # left and right, real and imaginary
        masks = self.weigh(x.to(told[0].dtype), told).float().unflatten(1, (2, len(SOURCES), 2))
        out = torch.complex(masks[:, 0], masks[:, 1]) * heard[:, None]
        y = torch.istft(out.flatten(0, 2).transpose(1, 2), WINDOW, HOP, window=window, length=y.shape[-1])
        return y.unflatten(0, (songs, len(SOURCES), 2))

    def weigh(self, x, told):
        def add(x, more):
            return x + F.pad(more, (0, 0, 0, 0, 0, x.shape[1] - more.shape[1]))

        def places(n):
            return angles(torch.outer(torch.arange(n, device=x.device), 10000 ** (-torch.arange(0, HEAD, 2, device=x.device) / HEAD)))

        x = add(self.encoder(x), told[0])
        across, skips, before = places(BANDS), [], 1
        for layer, stride, more in zip(self.layers, STRIDES, told[1:]):
            if stride > before:
                skips.append(x)
                x = self.downsample[len(skips) - 1](x)
            elif stride < before:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
            x, before = add(layer(x, places(x.shape[1]), across), more), stride
        return self.decoder(x)


@lru_cache(maxsize=1)
def networks():
    nets = []
    for make, path in zip((Encoder, Separator), fetch()):
        with torch.device("meta"):
            net = make()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True), assign=True)
        nets.append(net.eval().requires_grad_(False))
    return nets


def separate(y, device, shift=SHIFT, together=1):
    """y [2, samples] at RATE -> [SOURCES, 2, samples]. The stretches begin `shift` apart and fade into each other; the song goes on
    mirrored beyond both ends, so that every part of it is heard with what is around it."""
    kind = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
    encoder, separator = (net.to(kind).to(device) for net in networks())
    length, edge, fade = y.shape[1], LENGTH - shift, LENGTH // 10
    edge = edge if length > 2 * edge else 0
    y = F.pad(y, (edge, edge), mode="reflect")
    total, weight = torch.zeros(len(SOURCES), *y.shape), torch.zeros(y.shape[1])
    starts = range(0, edge + length, shift)
    with torch.inference_mode():
        for i in range(0, len(starts), together):
            some = [y[:, s:s + LENGTH] for s in starts[i:i + together]]
            for n in dict.fromkeys(x.shape[1] for x in some):  # only the last ones are shorter
                x = torch.stack([x for x in some if x.shape[1] == n]).to(device)
                whole = F.pad(x, (0, LENGTH - n), mode="reflect" if n > LENGTH // 2 else "constant")
                parts = separator(whole, encoder(x))[..., :n].cpu()
                for s, part in zip([s for s, x in zip(starts[i:], some) if x.shape[1] == n], parts):
                    w = torch.ones(n)
                    if s:
                        w[:fade] = torch.linspace(0, 1, fade)[:n]
                    if s + n < y.shape[1]:
                        w[n - fade:] = torch.linspace(1, 0, fade)
                    total[..., s:s + n] += part * w
                    weight[s:s + n] += w
    return (total / weight)[..., edge:edge + length]
