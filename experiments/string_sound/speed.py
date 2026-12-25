"""Time one CUDA training loop at a time. Same initial weights and draws for the last three trials.

python -m experiments.string_sound.speed --steps 400
"""
import argparse
import time

import numpy as np
import torch

from models.stringnet import data, model, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()
    torch.set_num_threads(3)
    mix = data.Mixture({"songs": .47, "new": .08, "guitarset": .15, "made": .3})
    weights, test = mix.weights(0), mix.heard_later(0)
    mix.notes = {k: v.cuda() for k, v in mix.notes.items()}
    draws = model.draw(weights, args.steps, args.batch, 0)
    assert not np.isin(draws.numpy(), test).any()
    print(f"{len(draws)} steps of {args.batch} clips, {mix.size} clips on device", flush=True)

    def trial(name, steps, fixed, graph, bf16):
        torch.manual_seed(0)
        net = model.StringNet().cuda()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model.fit(mix.notes, weights, net, steps, size=args.batch, where="cuda", draws=draws[:steps] if fixed else None,
                  fast=graph, bf16=bf16)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20
        assert net.conv[1].num_batches_tracked.item() == steps
        if name:
            said = model.says(net, mix.notes, test)
            assert np.isfinite(said).all()
            right = np.mean(said.argmax(1) == mix.songs["string"][test])
            print(f"{name}: {steps/seconds:.1f} steps/s, {1e3*seconds/steps:.3f} ms, {peak:.0f} MiB, fold 0 {100*right:.2f}%", flush=True)

    for name, fixed, graph, bf16 in (("original", False, False, False), ("fixed", True, False, False),
                                      ("graph", True, True, False), ("graph-bf16", True, True, True)):
        trial(None, min(30, args.steps), fixed, graph, bf16)
        trial(name, args.steps, fixed, graph, bf16)


if __name__ == "__main__":
    main()
