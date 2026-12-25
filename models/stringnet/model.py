"""Training a network to hear strings."""
import numpy as np
import torch

from leadsheet.guitar.stringnet import LOWEST, PITCHES, FRETS, NO, StringNet, like, batch, says


def shaken(picture, envelope):
    """As another amplifier, room and pickup would give them: overtones louder or softer, a little noise."""
    n = len(picture)

    def tilt(size):
        k = torch.linspace(0, 1, size, device=picture.device)
        return sum(torch.randn(n, 1, device=picture.device) * 0.09 * torch.cos(np.pi * j * k[None]) for j in range(5))

    picture = picture + tilt(24)[:, None, :, None] + (torch.rand(n, 1, 1, 1, device=picture.device) - 0.5) * 0.1 + torch.randn_like(picture) * 0.02
    envelope = envelope + tilt(48)[:, None] + torch.randn_like(envelope) * 0.02
    return picture.clamp(0, 1.2), envelope.clamp(0, 1.2)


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
