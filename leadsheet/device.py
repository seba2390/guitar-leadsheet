"""The graphics card or the processor: which there is, and taking turns on it."""
import threading

one_at_a_time = threading.RLock()  # networks take turns on the graphics card, while others get their sound ready


def best_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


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
