"""Where on the neck a guitarist plays a note: learned from tabs and from the recordings of the songs.

A small recurrent network reads the notes of a song, in order, together with what FretNet hears of the
string of each (`fretnet.string_costs`) and of the same pitch in the whole song. It gives each string's
probability for every note. It learned from lists of notes like the ones it gets: other players' notes
in between, some of the guitarist's missing. A guitarist plays a pitch on one string nearly all through
a song, so the answers for a pitch are then averaged over the song.
`python -m benchmark.train_fingering` trains it, on the train songs only.
"""
import sys
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path

import numpy as np

from .tuning import STANDARD

WEIGHTS = Path(__file__).with_name("data") / "fingering.pt"
TOGETHER = 0.03   # seconds between notes of one stroke
LOWEST, FRETS, PITCHES = 36, 22, 52  # from C2: a string can be tuned lower than the others
UNLIKELY = 12.0   # what an impossible string costs, at most
FAINT = 8.0       # from this cost on, a string is as good as not heard
SONG = 1.0        # what the whole song says about a pitch, against the note itself
EAR = 0.2         # what the sound of a string counts next to what the network makes of it


def in_order(starts, pitches):
    """The order the network reads notes in: stroke by stroke, each from its lowest note."""
    by_time = np.argsort(starts, kind="stable")
    stroke = np.zeros(len(starts), int)
    stroke[by_time] = np.cumsum(np.diff(starts[by_time], prepend=starts[by_time[:1]]) > TOGETHER)
    return np.lexsort((pitches, stroke))


def over_song(pitches, x):
    """For each note the mean of `x` (a row per note) over all notes of its pitch."""
    _, which, count = np.unique(pitches, return_inverse=True, return_counts=True)
    total = np.zeros((len(count), x.shape[1]))
    np.add.at(total, which, x)
    return (total / count[:, None])[which]


def ears(costs, pitches):
    """What the network is told of the sound of each note: the six strings' costs, 0 to 1, the note's own
    and the song's for its pitch."""
    own = np.minimum(costs, FAINT) / FAINT
    return np.c_[own, over_song(pitches, own)]


def inputs(starts, pitches, lengths, heard=None, strings=STANDARD):
    """What the network sees of each note, for notes `in_order`: (pitch, place in the stroke, notes in
    the stroke) and (time since the note before, length, step from the note before, `ears`, 1 if there
    are any, how far each string is from standard tuning)."""
    gap = np.diff(starts, prepend=starts[0])
    new = gap > TOGETHER
    new[0] = True
    stroke = np.cumsum(new) - 1
    at = np.arange(len(starts))
    place = at - np.maximum.accumulate(np.where(new, at, 0))
    size = np.bincount(stroke)[stroke]
    whole = np.c_[np.clip(pitches - LOWEST, 0, PITCHES - 1), np.minimum(place, 5), np.minimum(size, 6)]
    real = np.c_[np.log1p(np.clip(gap, 0, 3) * 10), np.log1p(np.clip(lengths, 0, 3) * 10),
                 np.diff(pitches, prepend=pitches[0]) / 12,
                 np.zeros((len(starts), 12)) if heard is None else heard, np.full(len(starts), heard is not None),
                 np.tile(np.subtract(strings, STANDARD), (len(starts), 1))]
    return whole.astype(np.int64), real.astype(np.float32)


def build(hidden=320, layers=3):
    import torch
    from torch import nn

    class Fingering(nn.Module):
        def __init__(self):
            super().__init__()
            self.pitch, self.place, self.size = nn.Embedding(PITCHES, 48), nn.Embedding(6, 8), nn.Embedding(7, 8)
            self.reads = nn.LSTM(86, hidden, layers, batch_first=True, bidirectional=True, dropout=0.2)
            self.string = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * hidden, 6))
            self.register_buffer("open", torch.tensor(STANDARD) - LOWEST, persistent=False)

        def forward(self, whole, real):
            x = torch.cat((self.pitch(whole[..., 0]), self.place(whole[..., 1]), self.size(whole[..., 2]), real), -1)
            fret = whole[..., :1] - self.open - real[..., -6:]
            return self.string(self.reads(x)[0]).masked_fill((fret < 0) | (fret > FRETS), -1e4)

    return Fingering()


@lru_cache(maxsize=6)
def load(path=WEIGHTS, device="cpu"):
    import torch
    net = build()
    net.load_state_dict({k: v.float() for k, v in torch.load(path, map_location="cpu", weights_only=True).items()})
    return net.to(device).eval()


def string_costs(notes, net=None, heard=None, strings=STANDARD):
    """For each note, what each of the six strings costs: minus the log of its probability and a part of what
    it costs by ear, plus the song's mean of that for its pitch. `heard`: what they cost by ear (notes x 6,
    fretnet.string_costs); `strings`: what the open ones sound."""
    import torch
    if not notes:
        return np.zeros((0, 6))
    starts, pitches, ends = (np.array([n[k] for n in notes]) for k in ("start", "pitch", "end"))
    order = in_order(starts, pitches)
    ear = None if heard is None else ears(np.asarray(heard), pitches)[order]
    whole, real = inputs(starts[order], pitches[order], (ends - starts)[order], ear, strings)
    # PyTorch 2.16 fails in oneDNN's LSTM on Apple chips ("could not create a primitive"): go without it there
    plain = torch.backends.mkldnn.flags(enabled=False) if sys.platform == "darwin" else nullcontext()
    net = net or load()
    device = next(net.parameters()).device
    with torch.no_grad(), plain:
        logits = net(torch.from_numpy(whole)[None].to(device), torch.from_numpy(real)[None].to(device))[0].cpu()
    out = np.empty((len(notes), 6))
    out[order] = np.minimum(-torch.log_softmax(logits, -1).numpy(), UNLIKELY)
    if heard is not None:
        out += EAR * np.minimum(heard, FAINT)
    return out + SONG * over_song(pitches, out)
