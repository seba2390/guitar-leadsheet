"""Training a network to hear strings."""
from contextlib import nullcontext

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


def loss_of(notes, net, rows, where, smooth):
    x = batch(notes, rows, where)
    if net.sound:
        x[0], x[1] = shaken(x[0], x[1])
    said, can = torch.log_softmax(net(*x).float(), 1), (x[5] >= 0) & (x[5] <= FRETS)
    right = said.gather(1, notes["string"][rows].to(where)[:, None])[:, 0]
    return -((1 - smooth) * right + smooth * said.masked_fill(~can, 0).sum(1) / can.sum(1)).mean()


def fit(notes, weights, net, steps, pace=1e-3, size=128, smooth=0.1, seed=0, where="cpu",
        fast=False, bf16=False, draws=None):
    """Fit one fold. The CUDA graph replays augmentation, inference and backpropagation.
    AdamW stays outside so OneCycleLR still changes both the learning rate and momentum every step.
    Pass draws of shape (steps, size) to compare implementations on identical batches."""
    if (fast or bf16) and where != "cuda":
        raise ValueError("CUDA is required for fast training or bfloat16")
    torch.manual_seed(seed)
    net = net.to(where).train()
    if fast:
        net.to(memory_format=torch.channels_last)
        if draws is None:
            draws = draw(weights, steps, size, seed)
    if draws is not None:
        draws = draws.to(where)
    else:
        weights = torch.as_tensor(weights, dtype=torch.float, device=where)
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=0.02, fused=True if fast else None)
    slope = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps)

    def backward(rows):
        best.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            loss = loss_of(notes, net, rows, where, smooth)
        loss.backward()

    graph = None
    if fast:
        graph = torch.cuda.CUDAGraph()
        fixed = torch.empty(size, device=where, dtype=torch.long)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream) if fast else nullcontext():
        for i in range(steps):
            rows = draws[i] if draws is not None else torch.multinomial(weights, size, replacement=True)
            if graph is None or i < 5:
                backward(rows)
            else:
                fixed.copy_(rows)
                if i == 5:
                    # The first five updates warm the kernels. Capturing records work without executing it.
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        backward(fixed)
                graph.replay()
            best.step()
            slope.step()
    if fast:
        torch.cuda.current_stream().wait_stream(stream)
    return net.eval()


def draw(weights, steps, size, seed):
    """Sample once on the CPU, keeping double precision for the small weights and zero for held-out artists."""
    rng = torch.Generator().manual_seed(seed)
    return torch.multinomial(torch.as_tensor(weights, dtype=torch.float64), steps * size, replacement=True,
                             generator=rng).view(steps, size)
