"""The whole shape the guitarist holds in each chord, as guitarists play them.

A network read thousands of tabs of the SynthTab collection (benchmark/train_shapes.py), made to look like
what a listener gets: notes missing, other players' and wrong ones in between, strings and chord names partly
wrong. For every chord of a song it looks at the notes heard in it, where they were placed on the neck, the
same where the song has this chord again, and at the other chords around, and then says fret by fret, from the
lowest string up, what is held. `voicing` weighs its likeliest shapes against each pitch's own chance.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import chords
from .tuning import STANDARD

WEIGHTS = Path(__file__).with_name("data") / "shapes.pt"
LOW, PITCHES = 36, 48         # the pitches looked at, from C2
FRETS = 21                    # muted, open, 1 to 19
TOGETHER = 48                 # chords that are read together
OVER = 0.03                   # seconds that a note must share with a chord
PLACED = 0.6                  # what a note on its string counts
CLUES = 5 * PITCHES + 2 * 6 * FRETS + 12 + 12 + 2 + 6
KINDS = len(chords.QNAMES)
TONES = np.array(chords.MASK, float)  # qualities x semitones above the root


def _shared(segs, start, end):
    """(which chord, which note, how much of the chord they share), for all that do."""
    both = np.minimum(end[None], segs[:, 1:2]) - np.maximum(start[None], segs[:, :1])
    i, n = np.nonzero(both > OVER)
    return i, n, both[i, n] / (segs[i, 1] - segs[i, 0])


def _elsewhere(x, name, long):
    """The mean of the other chords of the same name; 0 if there are none."""
    _, name = np.unique(name, return_inverse=True)
    total, time = np.zeros((name.max() + 1, x.shape[1])), np.bincount(name, long)
    np.add.at(total, name, x * long[:, None])
    rest = time[name] - long
    return np.where(rest[:, None] > 1e-3, (total[name] - x * long[:, None]) / np.maximum(rest, 1e-3)[:, None], 0)


def clues(segs, root, kind, notes, placed, strings=STANDARD):
    """(chords, CLUES). `segs`: their starts and ends; `kind`: places in chords.QNAMES; `notes`: rows of start, end,
    pitch and chance, also of those not sure enough for the tab; `placed`: rows of start, end, string, fret."""
    n, long = len(segs), np.minimum(segs[:, 1] - segs[:, 0], 8.0)
    notes = notes[(notes[:, 2] >= LOW) & (notes[:, 2] < LOW + PITCHES)]
    i, k, part = _shared(segs, notes[:, 0], notes[:, 1])
    at, sure = i * PITCHES + notes[k, 2].astype(int) - LOW, notes[k, 3]
    share = np.minimum(np.bincount(at, part * sure, n * PITCHES).reshape(n, -1), 1.5)
    starts = np.bincount(at, sure * (notes[k, 0] >= segs[i, 0] - 0.05), n * PITCHES).reshape(n, -1)
    placed = placed[(placed[:, 3] >= 0) & (placed[:, 3] < FRETS - 1)]
    i, k, part = _shared(segs, placed[:, 0], placed[:, 1])
    at = (i * 6 + placed[k, 2].astype(int)) * FRETS + placed[k, 3].astype(int) + 1
    where = np.minimum(np.bincount(at, PLACED * part, n * 6 * FRETS).reshape(n, -1), 1.5)
    name = root * KINDS + kind
    tones = TONES[kind][np.arange(n)[:, None], (np.arange(12) - root[:, None]) % 12]
    return np.concatenate([
        share, np.log1p(starts), _elsewhere(share, name, long), np.log1p(_elsewhere(starts, name, long)),
        np.repeat((share * long[:, None]).sum(0)[None] / long.sum(), n, 0), where, _elsewhere(where, name, long), np.eye(12)[root], tones,
        np.log(long)[:, None], np.log1p(np.bincount(name)[name])[:, None] / 3,
        np.tile(np.subtract(strings, STANDARD), (n, 1)) / 2], 1).astype(np.float32)


def build(width=384, layers=3, drop=0.15):
    import torch
    from torch import nn

    class Shapes(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Sequential(nn.Linear(CLUES, 2 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * width, width))
            self.straight = nn.Linear(CLUES, width)
            layer = nn.TransformerEncoderLayer(width, 8, 2 * width, drop, "gelu", batch_first=True, norm_first=True)
            self.song = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.held, self.string = nn.Parameter(torch.randn(6, FRETS, width) / 50), nn.Parameter(torch.randn(6, width) / 50)
            self.fret = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(512, 512), nn.GELU(), nn.Linear(512, FRETS))

        def read(self, x, empty=None):
            """(songs, chords, CLUES) -> what is known of every chord. `empty`: places without one."""
            x = self.first(x) + self.straight(x)
            return self.song(x, src_key_padding_mask=empty) + x

        def next(self, known, below, k):
            """The logits of string `k` being muted, open, on fret 1, ... given the same of the strings below."""
            return self.fret(known + self.string[k] + sum(self.held[j][below[..., j]] for j in range(k)))

        def forward(self, x, frets, empty):
            known = self.read(x, empty)
            return torch.stack([self.next(known, frets, k) for k in range(6)], -2)

    return Shapes()


@lru_cache(maxsize=6)
def load(path=WEIGHTS, device="cpu"):
    import torch
    net = build()
    net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()})
    return net.to(device).eval()


def likely(x, net, many=64):
    """The likeliest shapes of each chord: (chords, many, 6) frets, -1 where muted, and the log of their chances."""
    import torch
    with torch.no_grad():
        x, known = torch.as_tensor(x).to(next(net.parameters()).device), []
        for a in range(0, len(x), TOGETHER):  # the last lot is filled up with the chords before it
            lot = x[max(min(a, len(x) - TOGETHER), 0):a + TOGETHER]
            known.append(net.read(lot[None])[0][-len(x[a:a + TOGETHER]):])
        known = torch.cat(known)[:, None]
        frets, chance = torch.zeros(len(x), 1, 0, dtype=torch.long, device=x.device), torch.zeros(len(x), 1, device=x.device)
        for k in range(6):
            logp = torch.log_softmax(net.next(known.expand(-1, frets.shape[1], -1), frets, k), -1)
            chance, at = (chance[..., None] + logp).flatten(1).topk(min(many, logp.shape[1] * FRETS), 1)
            frets = torch.cat([frets.gather(1, (at // FRETS)[..., None].expand(-1, -1, k)), (at % FRETS)[..., None]], -1)
    return frets.cpu().numpy() - 1, chance.cpu().numpy()
