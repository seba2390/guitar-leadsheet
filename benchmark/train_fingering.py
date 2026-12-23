"""Train the app's fingering model (leadsheet/fingering.py) on the tabs of the tuning songs.

    python -m benchmark.train_fingering            five-fold check, by artist: how often is the string right?
    python -m benchmark.train_fingering --save     train on all of them and write leadsheet/data/fingering.pt

Only the notes of the tabs are read, no recordings; held-out songs are never opened.
"""
import argparse
import hashlib

import numpy as np

from leadsheet import fingering

from . import catalog, tabs

FOLDS, BATCH, LENGTH, EPOCHS = 5, 24, 256, 14
WRONG = [-12, 12, 7, -5, 3, -2, 2, 5]  # semitones a transcriber's false notes lie from true ones


def tracks(songs, data=catalog.DATA):
    """Every six-string guitar track in standard tuning, or all strings down alike: its notes as frets."""
    found, seen = [], set()
    for song in songs:
        file = catalog.tab_of(song.id, data)
        if song.split != "tuning" or not file:
            continue
        tab = tabs.read(file)
        for t in tab.tracks:
            if t.program not in range(24, 32) or len(t.tuning) != 6 or len(set(np.subtract(t.tuning, tabs.STANDARD))) > 1:
                continue
            notes = np.array(sorted({(n.start, n.string, n.fret, n.end - n.start) for n in t.notes
                                     if 0 <= n.fret <= fingering.FRETS}))
            if len(notes) < 100:
                continue
            same = hashlib.md5(notes[:, 1:3].tobytes()).digest()  # a doubled guitar counts once
            if same not in seen:
                seen.add(same)
                found.append((fold(song.artist), notes))
    return found


def fold(artist):
    return int(hashlib.md5(artist.encode()).hexdigest(), 16) % FOLDS


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that was not trained on this artist."""
    return data / f"fingering-fold{fold(artist)}.pt"


def as_heard(notes, rng, missing=0.0, false=0.0):
    """(starts, pitches, lengths, strings) as a transcriber might give them: some notes missing, some
    false (string -100), none quite on time."""
    notes = notes[rng.random(len(notes)) >= missing]
    start, string, fret, length = notes.T
    pitch, string = np.array(tabs.STANDARD)[string.astype(int)] + fret.astype(int), string.astype(int)
    extra = rng.integers(len(notes), size=int(false * len(notes))) if len(notes) else np.zeros(0, int)
    start = np.r_[start, start[extra]] + rng.normal(0, 0.008, len(start) + len(extra))
    pitch = np.r_[pitch, np.clip(pitch[extra] + rng.choice(WRONG, len(extra)), 40, 86)]
    length, string = np.r_[length, length[extra]] * rng.uniform(0.4, 1.1, len(start)), np.r_[string, np.full(len(extra), -100)]
    order = fingering.in_order(start, pitch)
    return start[order], pitch[order], length[order], string[order]


def train(found, epochs=EPOCHS, seed=0):
    import torch
    torch.manual_seed(seed)
    rng, net = np.random.default_rng(seed), fingering.build()
    steps = max(int(epochs * sum(len(n) for _, n in found) / (LENGTH * BATCH)), 1)
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, 4e-3, total_steps=steps)
    share = np.array([min(len(n), 3000) for _, n in found], float)
    for _ in range(steps):
        whole = np.zeros((BATCH, LENGTH, 3), np.int64)
        real = np.zeros((BATCH, LENGTH, 3), np.float32)
        want = np.full((BATCH, LENGTH), -100)
        for i, j in enumerate(rng.choice(len(found), BATCH, p=share / share.sum())):
            notes = found[j][1]
            a = rng.integers(max(len(notes) - LENGTH, 1))
            start, pitch, length, string = as_heard(notes[a:a + LENGTH], rng, rng.uniform(0, 0.5), rng.uniform(0, 0.5))
            n = min(len(start), LENGTH)
            w, r = fingering.inputs(start, pitch, length)
            whole[i, :n], real[i, :n], want[i, :n] = w[:n], r[:n], string[:n]
        loss = torch.nn.functional.cross_entropy(net(torch.from_numpy(whole), torch.from_numpy(real)).reshape(-1, 6),
                                                 torch.from_numpy(want).reshape(-1), ignore_index=-100)
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        pace.step()
    return net.eval()


def right(net, notes, missing=0.0, false=0.0):
    """The share of the notes whose string the network finds."""
    start, pitch, length, string = as_heard(notes, np.random.default_rng(1), missing, false)
    heard = [{"start": s, "end": s + d, "pitch": int(p)} for s, p, d in zip(start, pitch, length)]
    return float((fingering.string_costs(heard, net).argmin(1) == string)[string >= 0].mean())


def check(job):
    import torch
    torch.set_num_threads(2)
    k, found = job
    net = train([x for x in found if x[0] != k])
    return [(right(net, n), right(net, n, 0.4, 0.4)) for f, n in found if f == k], {p: v for p, v in net.state_dict().items()}


def main():
    import multiprocessing

    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    found = tracks(catalog.load())
    print(f"{len(found)} tracks, {sum(len(n) for _, n in found)} notes", flush=True)
    if args.save:
        torch.save({k: v.half() for k, v in train(found).state_dict().items()}, fingering.WEIGHTS)
        return print("wrote", fingering.WEIGHTS)
    with multiprocessing.get_context("spawn").Pool(FOLDS) as pool:
        done = pool.map(check, [(k, found) for k in range(FOLDS)])
    a, b = 100 * np.mean([r for rows, _ in done for r in rows], 0)
    print(f"right string, artists not trained on: {a:.1f}% of true notes; {b:.1f}% with 40% missing and 40% false ones")
    for k, (_, state) in enumerate(done):
        torch.save(state, catalog.DATA / f"fingering-fold{k}.pt")  # for scoring the engine without having seen the artist


if __name__ == "__main__":
    main()
