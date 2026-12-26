"""Bound the cost of rebuilding the symbolic models without benchmark artists."""
import cProfile
import pstats
import time
from contextlib import nullcontext

import numpy as np

from benchmark import catalog, run
from models.common import synthtab
from models.fingering import train as fingers
from models.shapes import train as shapes


def measure(label, function, *args):
    with cProfile.Profile() as profile:
        start = time.perf_counter()
        result = function(*args)
    print(label, round(time.perf_counter()-start, 3))
    pstats.Stats(profile).sort_stats("cumtime").print_stats(10)
    return result


def trials(songs):
    rng = np.random.default_rng(42)
    heard = synthtab.Heard()
    for _ in range(3):
        get = synthtab.picker(songs, lambda s: sum(len(c) for _, c in s[3]))
        for _ in range(shapes.BATCH):
            shapes.practice(rng, get(rng), heard)


if __name__ == "__main__":
    run._start(nullcontext())
    for s in catalog.train_songs()[:2]:
        measure("fingering input", fingers.heard, s, "off")
    songs = measure("read", synthtab.songs)
    shaped = measure("chords", lambda: [v for x in songs[:300] if (v := shapes.with_chords(x))])
    measure("shape batch", trials, shaped)
    measure("fingering", fingers.train, songs, (), None, 60, 48, .001)
    measure("shape network", shapes.train, shaped, synthtab.Heard(), 60)
