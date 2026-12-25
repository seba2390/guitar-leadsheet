"""Train the network that knows whole shapes (leadsheet/guitar/shapenet.py) on SynthTab's guitars.

    python -m models.shapes.train            train it and write leadsheet/data/shapes.pt

The train songs only lend it how sure the engine is of right and wrong notes. They were tried for practice
too: they are so few that it learned them by heart and did worse on other songs. So there is no five-fold check,
and `benchmark.run --set tuning --opt tuning=tab` scores what is written here. Run it after models.common.synthtab,
and after benchmark.run has heard the songs and models.notes has made its models; validation and test
songs are never opened. It takes half an hour with a graphics card.
"""
import argparse
import multiprocessing

import numpy as np

from benchmark import catalog
from leadsheet.guitar import shapenet
from leadsheet.notes import notechooser
from ..common import synthtab
from ..tuning import train as train_tuning

STEPS, BATCH, PACE, WORKERS = 27000, 64, 6e-4, 12
LONGEST, SHORTEST, FEWEST = 6.0, 0.35, 6    # seconds of a chord, and how many a guitar must have
TRIADS = np.array([shapenet.TONES[:, (np.arange(12) - r) % 12] for r in range(12)])  # roots x qualities x pitch classes


# ---- the chords of SynthTab's guitars

def held(notes, start, end, strings):
    """The fret held longest on each string that sounds a tenth of the time, -1 on the others: as `score.held`."""
    both = np.minimum(notes[:, 0] + notes[:, 3], end) - np.maximum(notes[:, 0], start)
    k, time = both > 0.05, np.zeros((6, 24))
    string = notes[k, 1].astype(int)
    np.add.at(time, (string, (notes[k, 2] - np.array(strings)[string]).astype(int).clip(0, 23)), both[k])
    return np.where(time.sum(1) >= 0.1 * (end - start), time.argmax(1), -1)


def chords_of(notes, strings):
    """Rows of start, end and six frets: a new chord begins where the hand moves on two strings or most of those struck."""
    starts, first = notes[:, 0], np.flatnonzero(np.diff(notes[:, 0], prepend=-9) > 0.03)
    cuts, hand = [starts[0]], {}
    for a, b in zip(first, np.r_[first[1:], len(notes)]):
        now = dict(zip(notes[a:b, 1].astype(int).tolist(), notes[a:b, 2].tolist()))
        moved = sum(s in hand and hand[s] != p for s, p in now.items())
        if hand and (moved >= 2 or len(now) > 1 and moved >= max(1, len(now) / 2) or starts[a] - cuts[-1] > LONGEST):
            cuts.append(starts[a])
            hand = {}
        hand.update(now)
    cuts.append(min((notes[-8:, 0] + notes[-8:, 3]).max(), cuts[-1] + LONGEST))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if SHORTEST <= b - a <= 8:
            i, j = np.searchsorted(starts, [a - 8, b])
            frets = held(notes[i:j], a, b, strings)
            if (frets >= 0).sum() >= 3 and frets.max() < shapenet.FRETS - 1:
                out.append((a, b, *frets))
    return np.array(out, np.float32).reshape(-1, 8)


def with_chords(song):
    """(name, guitars, basses, [(which guitar, its chords)]), or None if no guitar has enough."""
    found = [(k, chords_of(notes, strings)) for k, (notes, _, strings) in enumerate(song[1])]
    found = [(k, c) for k, c in found if len(c) >= FEWEST]
    return (*song, found) if found else None


# ---- the same as a listener has it

def sounding(segs, notes):
    """How long each pitch class sounds in each chord."""
    out = np.zeros((len(segs), 12))
    if len(notes):
        i, n, part = shapenet._shared(segs, notes[:, 0], notes[:, 0] + notes[:, 3])
        np.add.at(out, (i, notes[n, 2].astype(int) % 12), part)
    return out


def named(classes, bass):
    """(root, quality) that fit the pitch classes of each chord best; `bass`: how much each of them is the bass."""
    x = classes / np.maximum(classes.max(1, keepdims=True), 1e-6)
    strong = np.minimum(2 * x, 1)
    fit = np.einsum("np,rqp->nrq", 1.8 * strong - 0.9 * (x < 0.1), TRIADS) - 0.8 * strong.sum(1)[:, None, None]
    best = (fit + (0.5 * bass + 0.2 * x)[:, :, None]).reshape(len(x), -1).argmax(1)
    return best // shapenet.KINDS, best % shapenet.KINDS


def keys(rng, segs, root, kind):
    """A keyboard that plays the chords, held or repeated."""
    rows = []
    for (a, b), r, q in zip(segs, root, kind):
        low = rng.integers(45, 66)
        chord = [p for p in range(low, low + 16) if shapenet.TONES[q][(p - r) % 12]][:rng.integers(2, 6)]
        rows += [(t + rng.normal(0, 0.01), -1, p, min(b - t, 2)) for t in np.arange(a, b, rng.choice([0.25, 0.5, 1, 9])) for p in chord]
    return np.array(rows, float).reshape(-1, 4)


def tune(rng, segs, root):
    """Someone singing or playing a tune over them."""
    n = int((segs[-1, 1] - segs[0, 0]) * rng.uniform(0.5, 3))
    start = np.sort(rng.uniform(segs[0, 0], segs[-1, 1], n))
    pitch = rng.integers(52, 80) + np.cumsum(rng.choice([-2, -1, 0, 0, 1, 2], n))
    r = root[np.searchsorted(segs[:, 0], start, "right").clip(1) - 1]
    pitch = np.where(rng.random(n) < 0.5, pitch - (pitch - r) % 12 + rng.choice([0, 4, 7], n), pitch)
    return np.c_[start, np.full(n, -1), pitch, rng.uniform(0.1, 0.9, n)]


def on_strings(rng, notes, strings):
    """Rows of start, end, string, fret as the engine would place the notes that are sure enough: wrong ones often a pitch at a time."""
    notes, opens = notes[notes[:, 3] > notechooser.KEEP], np.array(strings)
    pitch, true = notes[:, 2].astype(int), notes[:, 4].astype(int)
    step = rng.choice([-1, 1], 128) * (rng.random(128) < rng.uniform(0, 0.45))
    step = np.where(rng.random(len(notes)) < 0.08, rng.choice([-1, 1], len(notes)), step[pitch.clip(0, 127)])
    aside = np.clip(true + step, 0, 5)
    ok = (pitch >= opens[aside]) & (pitch - opens[aside] < 20)
    frets = pitch[:, None] - opens
    near = np.where((frets >= 0) & (frets < 15), np.abs(frets - rng.integers(8)) + 2 * rng.random(frets.shape), 99)
    string = np.where(true < 0, near.argmin(1), np.where(ok, aside, true))
    keep = (true >= 0) | (near.min(1) < 99)
    return np.c_[notes[:, :2], string, pitch - opens[string]][keep]


def practice(rng, song, heard):
    """(clues, frets + 1, weights) of up to TOGETHER chords of one guitar in a row."""
    _, guitars, basses, found = song
    k, rows = found[rng.integers(len(found))]
    first = rng.integers(max(len(rows) - shapenet.TOGETHER, 0) + 1)
    rows = rows[first:first + shapenet.TOGETHER].astype(float)
    segs, frets = rows[:, :2].copy(), rows[:, 2:].astype(int)
    if rng.random() < 0.5:  # ours are cut where the name changes, not the hand
        at = np.flatnonzero((rng.random(len(segs) - 1) < 0.15) & (segs[1:, 0] - segs[:-1, 1] < 0.3))
        segs[at, 1] = np.minimum(segs[at + 1, 1], segs[at, 0] + 8)
    segs[:, 0] += rng.normal(0, 0.05, len(segs))
    segs[:, 1] = np.maximum(segs[:, 1] + rng.normal(0, 0.05, len(segs)), segs[:, 0] + 0.2)
    notes, by, strings = guitars[k]
    near = lambda n: n[(n[:, 0] >= segs[0, 0] - 8) & (n[:, 0] < segs[-1, 1])]
    lower = [near(b) - (0, 0, by, 0) for b in basses[:2]]
    others = [near(g) + (0, 0, moved - by, 0) for j, (g, moved, _) in enumerate(guitars) if j != k][:2]
    bass = sum(sounding(segs, b) for b in lower) if lower else np.zeros((len(segs), 12))
    lowest = np.array([min(s + f for s, f in zip(strings, row) if f >= 0) % 12 for row in frets])
    bass = np.where(bass.any(1, keepdims=True), bass / np.maximum(bass.max(1, keepdims=True), 1e-6), np.eye(12)[lowest])
    root, kind = named(sounding(segs, near(notes)) + 0.5 * sum((sounding(segs, o) for o in others + lower), np.zeros((len(segs), 12))), bass)
    hard, more = rng.uniform(0.1, 1.3), []
    if rng.random() < 0.5 * min(hard, 1):
        more.append(keys(rng, segs, root, kind))
    if rng.random() < 0.6 * min(hard, 1):
        more.append(tune(rng, segs, root))
    noisy = heard(rng, song, k, segs[0, 0] - 8, segs[-1, 1], min(0.55 * hard, 0.7), 2 * hard, more)
    wrong = rng.random((2, len(segs))) < rng.uniform(0, 0.3, (2, 1))  # chord names, too
    root = np.where(wrong[0], (root + rng.choice([5, 7, 9, 3, 4, 8], len(segs))) % 12, root)
    kind = np.where(wrong[1], rng.choice(kind, len(segs)), kind)
    x = shapenet.clues(segs, root, kind, noisy, on_strings(rng, noisy, strings), strings)
    return x, frets + 1, np.sqrt(np.minimum(segs[:, 1] - segs[:, 0], 8))


def batches(songs, heard, seed=0):
    from torch.utils.data import get_worker_info
    rng, draw = np.random.default_rng([seed, get_worker_info().id]), synthtab.picker(songs, lambda s: sum(len(c) for _, c in s[3]))
    while True:
        x = np.zeros((BATCH, shapenet.TOGETHER, shapenet.CLUES), np.float32)
        frets, weight = np.zeros((BATCH, shapenet.TOGETHER, 6), np.int64), np.zeros((BATCH, shapenet.TOGETHER), np.float32)
        for i in range(BATCH):
            a, b, c = practice(rng, draw(rng), heard)
            x[i, :len(a)], frets[i, :len(a)], weight[i, :len(a)] = a, b, c
        yield x, frets, weight


def train(songs, heard, steps=STEPS, seed=0):
    """The mean of the network's weights over its last few hundred steps, which does better than any one of them."""
    import copy

    import torch

    class Practice(torch.utils.data.IterableDataset):
        def __iter__(self):
            return batches(songs, heard, seed)

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = shapenet.build().to(device)
    mean = copy.deepcopy(net)
    best = torch.optim.AdamW(net.parameters(), PACE, weight_decay=0.02)
    speed = torch.optim.lr_scheduler.OneCycleLR(best, PACE, total_steps=steps, pct_start=0.1)
    data = iter(torch.utils.data.DataLoader(Practice(), batch_size=None, num_workers=WORKERS, prefetch_factor=4))
    for step in range(1, steps + 1):
        x, frets, weight = (t.to(device) for t in next(data))
        with torch.autocast(device, torch.bfloat16):
            out = net(x, frets, weight == 0)
        loss = torch.nn.functional.cross_entropy(out.float().flatten(0, 2), frets.flatten(), reduction="none").view(frets.shape).sum(-1)
        loss = (loss * weight).sum() / weight.sum()
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        speed.step()
        if step % 5 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(list(mean.parameters()), list(net.parameters()), 0.01 if step > steps // 5 else 1.0)
        if step % (steps // 6) == 0:
            print(f"step {step}: loss {loss.item():.2f}", flush=True)
    return mean.eval()


def right(songs, heard, net, count=400):
    """How often it finds the whole shape in songs it didn't practise on."""
    rng, hits, draw = np.random.default_rng(1), [], synthtab.picker(songs, lambda s: sum(len(c) for _, c in s[3]))
    for _ in range(count):
        x, frets, _ = practice(rng, draw(rng), heard)
        hits.append((shapenet.likely(x, net, 16)[0][:, 0] == frets - 1).all(1).mean())
    return float(np.mean(hits))


def main():
    import torch

    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    known = [s for s in catalog.train_songs() if (run.RUNS / s.id / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        ours = [s for s in pool.map(train_tuning._look, known, chunksize=1) if s]
    heard = synthtab.Heard([(rows[:, 3], own, anyone) for s in ours for rows, own, anyone, _ in s["heard"]])
    with multiprocessing.Pool(args.jobs) as pool:
        songs = [s for s in pool.imap(with_chords, synthtab.songs(), chunksize=50) if s]
    print(f"{len(songs)} songs, {sum(len(c) for s in songs for _, c in s[3])} chords", flush=True)
    apart = slice(None, None, 50)
    net = train([s for i, s in enumerate(songs) if i % 50], heard, args.steps).cpu()
    torch.save({k: v.half() for k, v in net.state_dict().items()}, shapenet.WEIGHTS)
    catalog.keep_learned("shape_net", known)
    print(f"the whole shape right in songs it didn't practise on: {100 * right(songs[apart], heard, net):.1f}% of the chords; wrote",
          shapenet.WEIGHTS)


if __name__ == "__main__":
    main()
