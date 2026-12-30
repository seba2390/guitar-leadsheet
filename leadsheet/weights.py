"""Downloaded network weights: where they are kept, and getting them once.

    python -m leadsheet.weights        # download whatever is missing
"""
import hashlib
import os
import ssl
import urllib.request
from pathlib import Path


def folder():
    """torch's own cache (the app points TORCH_HOME at its models folder)."""
    import torch
    return Path(torch.hub.get_dir()) / "checkpoints"


def fetch(url, path, sha256):
    """Downloads `url` to `path` unless it is there. A file that does not match
    `sha256` is thrown away: weights are only ever what they are meant to be."""
    path = Path(path)
    if path.exists():
        return path
    try:  # python.org's Python on macOS has no certificates of its own
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, context=context, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                digest.update(chunk)
                f.write(chunk)
        if digest.hexdigest() != sha256:
            raise RuntimeError(f"{url} is not the file expected (sha256 {digest.hexdigest()})")
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)
    return path


def main():
    from .device import best_device, roomy
    from .notes import dettato, guitarnet
    from .rhythm import beatnet
    from .sound import fission
    for net in (guitarnet, dettato, beatnet):
        print("Successfully downloaded", net.fetch().name, flush=True)
    try:  # it runs on a graphics card with room for it only
        for path in fission.fetch() if roomy(best_device()) else ():
            print("Successfully downloaded", path.name, flush=True)
    except (OSError, RuntimeError) as e:  # large, and songs work without: the next one tries again
        print(f"Stem Fission isn't there yet: {e}", flush=True)


if __name__ == "__main__":
    main()
