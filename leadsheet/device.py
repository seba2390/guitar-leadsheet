"""The graphics card or the processor: which there is, and taking turns on it."""
import os
import threading

one_at_a_time = threading.RLock()  # networks take turns on the graphics card, while others get their sound ready


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if not torch.backends.mps.is_available():
        return "cpu"
    add_apart()
    return "mps"


def add_apart():
    """On Metal, has every network multiply first and add the bias after it. In one step PyTorch can get it wrong there without
    a word (2.9 and 2.16 on GitHub's virtual M1, not on an M1 Pro): Demucs then heard another guitar than on the processor."""
    import torch
    import torch.nn.functional as F
    if hasattr(F.linear, "in_one_step"):
        return
    linear = F.linear

    def apart(x, weight, bias=None):
        if bias is None or x.device.type != "mps":
            return linear(x, weight, bias)
        y = linear(x, weight)
        return y + bias if y.requires_grad or bias.requires_grad else y.add_(bias)  # in its place, for the memory

    apart.in_one_step = linear
    F.linear = apart  # nn.Linear and the attention of PyTorch both look it up here
    torch.backends.mha.set_fastpath_enabled(False)  # which would do it in one step by itself


def roomy(device):
    """Whether the largest network, Stem Fission, may run there. A Mac shares its memory with the graphics: with 7 GB it ran out."""
    return device == "cuda" or device == "mps" and os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") > 15 * 2 ** 30


def anywhere(work, device=None):
    """work(device) on the graphics card (CUDA or Metal), or on the processor where there is none or it refuses."""
    device = device or best_device()
    with one_at_a_time:
        try:
            return work(device)
        except (RuntimeError, NotImplementedError):
            if device == "cpu":
                raise
            return work("cpu")
