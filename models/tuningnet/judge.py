"""The judge: how much a passage looks and sounds like a guitar in this tuning.

It is shown the same notes under one tuning after another. Under each it sees on which fret of each string a note would lie, and
what the ear (ear.py) heard of that note there. So it never sees a tuning by name: only whether the hand could play this, whether
the open strings ring where they should, and whether something sounds below the lowest one. A tuning it never practised is judged
like any other."""
import torch
from torch import nn
from torch.nn import functional as F

from .ear import FRETS

SIGNS = 10          # of tuningfinder.signs and of lownet.py: whose a note is


def turned(x, angle):
    """x with each pair of numbers turned by an angle that grows with time, so that attention sees how far apart notes are"""
    a, b = x.chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1)


class Block(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n, self.m = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.o = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.f = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * width, width), nn.Dropout(drop))

    def forward(self, x, angle, there):
        b, n, w = x.shape
        q, k, v = self.q(self.n(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(turned(q, angle).type_as(v), turned(k, angle).type_as(v), v, attn_mask=there,
                                           dropout_p=self.drop if self.training else 0.)
        x = x + self.o(y.transpose(1, 2).reshape(b, n, w))
        return x + self.f(self.m(x))


class Judge(nn.Module):
    def __init__(self, width=192, layers=4, heads=6, drop=0.1, sound=True):
        super().__init__()
        self.sound, self.heads = sound, heads
        self.fret = nn.Embedding(6 * (FRETS + 2), width)          # too low for the string, each fret, too high
        self.hear = nn.Linear(6 * 3, width, bias=False)           # what the ear says of the place, and of the open string
        self.note = nn.Linear(4 + SIGNS + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads, drop) for _ in range(layers))
        self.n = nn.LayerNorm(width)
        self.weigh, self.says, self.string = nn.Linear(width, 1), nn.Linear(width, 1), nn.Linear(width, 7)
        self.register_buffer("turns", 2 * torch.pi / torch.logspace(-1, 2, width // heads // 2))  # from 0.1 to 100 seconds

    def forward(self, time, pitch, note, ear, there, opens):
        """time, pitch: b x n; note: b x n x (4 + SIGNS); ear: b x n x 6 x FRETS, zero where nothing was heard; there: b x n;
        opens: b x k x 6. Gives b x k, how much it looks like each, and b x k x n x 7, the string (6: not the guitar's)."""
        b, n = pitch.shape
        k = opens.shape[1]
        fret = pitch[:, None, :, None] - opens[:, :, None]                       # b k n 6
        place = (fret + 1).clamp(0, FRETS + 1)
        x = self.fret(place + torch.arange(6, device=place.device) * (FRETS + 2)).sum(3)
        on = (fret >= 0) & (fret < FRETS)
        heard = ear[:, None].expand(b, k, n, 6, FRETS).gather(4, fret.clamp(0, FRETS - 1)[..., None])[..., 0] * on
        parts = torch.cat((heard, heard * (fret == 0), on.type_as(heard)), 3)
        silent = (ear.abs().sum((2, 3)) == 0).type_as(note)[..., None]
        x = x + self.hear(parts.type_as(note)) * self.sound + self.note(torch.cat((note, silent), 2))[:, None]
        x = x.flatten(0, 1)
        angle = (time[..., None] * self.turns)[:, None, None].expand(b, k, 1, n, -1).flatten(0, 1)
        mask = there[:, None, None, None].expand(b, k, 1, 1, n).flatten(0, 1)
        for block in self.blocks:
            x = block(x, angle, mask)
        x = self.n(x).float().view(b, k, n, -1)
        weigh = torch.softmax(self.weigh(x)[..., 0].masked_fill(~there[:, None], -1e4), -1)
        return (weigh * self.says(x)[..., 0]).sum(-1), self.string(x)
