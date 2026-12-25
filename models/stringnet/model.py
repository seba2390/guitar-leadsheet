"""The network: a note's picture, the notes that sound with it and the guitar's tuning in, its string out."""
import numpy as np
import torch
from torch import nn

LOWEST, PITCHES = 36, 53  # of the pitches it knows
FRETS = 22                # the highest fret a string has
NO = -1e4                 # for a string that can't play the pitch
INPUTS = ("P", "M", "O", "near", "midi", "fret")  # as data.py keeps them


class StringNet(nn.Module):
    """`sound=False`: only the pitches and the tuning. What that gets right is habit, not hearing."""

    def __init__(self, sound=True, channels=48, hidden=256, drop=0.25):
        super().__init__()
        self.sound = sound
        if sound:
            def layer(a, b, stride):
                return [nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
            self.conv = nn.Sequential(*layer(9, channels, (1, 2)), *layer(channels, channels, (2, 1)),
                                      *layer(channels, 2 * channels, (1, 2)), nn.Conv2d(2 * channels, 16, 1), nn.ReLU())
            self.a = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(16 * 12 * 6, hidden), nn.ReLU())
            self.m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 48, 32), nn.ReLU())
        self.p = nn.Sequential(nn.Linear(PITCHES + 12 + 61, 64), nn.ReLU())
        self.o = nn.Sequential(nn.Dropout(drop), nn.Linear(64 + (hidden + 32 if sound else 0), 96), nn.ReLU(), nn.Linear(96, 6))

    def forward(self, picture, envelope, overlap, near, midi, fret):
        """`fret`: notes x 6, the fret this pitch has on each string (below 0: it is lower than the open string)"""
        can = (fret >= 0) & (fret <= FRETS)
        pitch = nn.functional.one_hot((midi - LOWEST).clamp(0, PITCHES - 1), PITCHES).float()
        x = self.p(torch.cat([pitch, fret.float().clamp(-12, 24) / 12, can.float(), near], 1))
        if self.sound:
            x = torch.cat([x, self.a(self.conv(torch.cat([picture, overlap[:, None]], 1))), self.m(envelope)], 1)
        return self.o(x).masked_fill(~can, NO)


def like(state):
    """An empty network of the size these weights were trained in, with the weights in it."""
    sound = "conv.0.weight" in state
    net = StringNet(sound, *((len(state["conv.0.weight"]), len(state["a.2.weight"])) if sound else ()))
    net.load_state_dict(state)
    return net


def shaken(picture, envelope):
    """As another amplifier, room and pickup would give them: overtones louder or softer, a little noise."""
    n = len(picture)

    def tilt(size):
        k = torch.linspace(0, 1, size, device=picture.device)
        return sum(torch.randn(n, 1, device=picture.device) * 0.09 * torch.cos(np.pi * j * k[None]) for j in range(5))

    picture = picture + tilt(24)[:, None, :, None] + (torch.rand(n, 1, 1, 1, device=picture.device) - 0.5) * 0.1 + torch.randn_like(picture) * 0.02
    envelope = envelope + tilt(48)[:, None] + torch.randn_like(envelope) * 0.02
    return picture.clamp(0, 1.2), envelope.clamp(0, 1.2)


def batch(notes, rows, where="cpu"):
    x = [notes[k][rows.to(notes[k].device)].to(where) for k in INPUTS]
    return [a.float() if a.dtype == torch.float16 else a for a in x]


def fit(notes, weights, net, steps, pace=1e-3, size=128, smooth=0.1, seed=0, where="cpu"):
    """Train on `notes` (data.py), each drawn as often as `weights` says. `smooth`: how much of the answer is spread over
    the strings that could play the note, as some tabs are a guess. `where`: cpu or cuda, where the notes should lie already."""
    torch.manual_seed(seed)
    weights, net = torch.as_tensor(weights, dtype=torch.float, device=where), net.to(where)
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=0.02)
    slope = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps)
    net.train()
    for _ in range(steps):
        rows = torch.multinomial(weights, size, replacement=True)
        x = batch(notes, rows, where)
        if net.sound:
            x[0], x[1] = shaken(x[0], x[1])
        said, can = torch.log_softmax(net(*x), 1), (x[5] >= 0) & (x[5] <= FRETS)
        right = said.gather(1, notes["string"][rows].to(where)[:, None])[:, 0]
        loss = -((1 - smooth) * right + smooth * said.masked_fill(~can, 0).sum(1) / can.sum(1)).mean()
        best.zero_grad()
        loss.backward()
        best.step()
        slope.step()
    return net.eval()


@torch.no_grad()
def says(net, notes, rows):
    """rows x 6: the logarithm of how likely the network finds each string."""
    where = next(net.parameters()).device
    return torch.cat([torch.log_softmax(net(*batch(notes, i, where)), 1).clamp(min=-12).cpu() for i in torch.as_tensor(rows).split(2048)]).numpy()
