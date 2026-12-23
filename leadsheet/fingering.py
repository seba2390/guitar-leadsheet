"""Where on the neck a guitarist plays a note: learned from tabs.

A small recurrent network reads the notes of a song, in order, and gives each string's probability
for every one of them, from what is played before, after and together with it. It has never heard
a sound: what the strings sound like is FretNet's part (`fretnet.string_costs`), and the two are added.
`python -m benchmark.train_fingering` trains it, on the tuning songs only.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from .shapes import TUNING

WEIGHTS = Path(__file__).with_name("data") / "fingering.pt"
TOGETHER = 0.03   # seconds between notes of one stroke
LOWEST, FRETS, PITCHES = int(TUNING[0]), 22, 48
UNLIKELY = 12.0   # what an impossible string costs, at most


def in_order(starts, pitches):
    """The order the network reads notes in: stroke by stroke, each from its lowest note."""
    by_time = np.argsort(starts, kind="stable")
    stroke = np.zeros(len(starts), int)
    stroke[by_time] = np.cumsum(np.diff(starts[by_time], prepend=starts[by_time[:1]]) > TOGETHER)
    return np.lexsort((pitches, stroke))


def inputs(starts, pitches, lengths):
    """What the network sees of each note, for notes `in_order`: (pitch, place in the stroke, notes in
    the stroke) and (time since the note before, length, step from the note before)."""
    gap = np.diff(starts, prepend=starts[0])
    new = gap > TOGETHER
    new[0] = True
    stroke = np.cumsum(new) - 1
    at = np.arange(len(starts))
    place = at - np.maximum.accumulate(np.where(new, at, 0))
    size = np.bincount(stroke)[stroke]
    whole = np.c_[np.clip(pitches - LOWEST, 0, PITCHES - 1), np.minimum(place, 5), np.minimum(size, 6)]
    real = np.c_[np.log1p(np.clip(gap, 0, 3) * 10), np.log1p(np.clip(lengths, 0, 3) * 10),
                 np.diff(pitches, prepend=pitches[0]) / 12]
    return whole.astype(np.int64), real.astype(np.float32)


def build(hidden=160):
    import torch
    from torch import nn

    class Fingering(nn.Module):
        def __init__(self):
            super().__init__()
            self.pitch, self.place, self.size = nn.Embedding(PITCHES, 48), nn.Embedding(6, 8), nn.Embedding(7, 8)
            self.reads = nn.LSTM(67, hidden, 2, batch_first=True, bidirectional=True, dropout=0.3)
            self.string = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, 6))
            self.register_buffer("open", torch.tensor(TUNING - LOWEST), persistent=False)

        def forward(self, whole, real):
            x = torch.cat((self.pitch(whole[..., 0]), self.place(whole[..., 1]), self.size(whole[..., 2]), real), -1)
            fret = whole[..., :1] - self.open
            return self.string(self.reads(x)[0]).masked_fill((fret < 0) | (fret > FRETS), -1e4)

    return Fingering()


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    import torch
    net = build()
    net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()})
    return net.eval()


def available():
    return WEIGHTS.exists()


def string_costs(notes, net=None):
    """For each note, what each of the six strings costs: minus the log of its probability."""
    import torch
    if not notes:
        return np.zeros((0, 6))
    starts, pitches, ends = (np.array([n[k] for n in notes]) for k in ("start", "pitch", "end"))
    order = in_order(starts, pitches)
    whole, real = inputs(starts[order], pitches[order], (ends - starts)[order])
    with torch.no_grad():
        logits = (net or load())(torch.from_numpy(whole)[None], torch.from_numpy(real)[None])[0]
    out = np.empty((len(notes), 6))
    out[order] = np.minimum(-torch.log_softmax(logits, -1).numpy(), UNLIKELY)
    return out
