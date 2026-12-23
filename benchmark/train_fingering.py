"""Train the app's fingering model (leadsheet/fingering.py) on the tabs and recordings of the tuning songs.

    python -m benchmark.train_fingering            five-fold check, by artist: how often is the string right?
    python -m benchmark.train_fingering --save     train on all of them and write leadsheet/data/fingering.pt

What the model gets in the app is not one guitarist's notes: two thirds are other players' or wrong. So
part of what it learns from is the engine's own notes of the recordings, on the strings the tab gives
them; the rest is the tabs' guitars with the tab's other players mixed in, notes left out and false ones
added, each with the sound of a real note of that pitch on that string.
Run it after benchmark.run has heard the songs; held-out songs are never opened.
"""
import argparse
import hashlib
import multiprocessing

import numpy as np

from leadsheet import fingering
from leadsheet.tab import MAX_FRET

from . import catalog, tabs

FOLDS, BATCH, LENGTH, STEPS = 5, 16, 256, 1000
REAL = 0.5                             # the share of the practice taken from recordings
WRONG = [-12, 12, 7, -5, 3, -2, 2, 5]  # semitones a transcriber's false notes lie from true ones
GUITARIST, GUITAR, OTHER = 2, 1, 0     # who plays a note: the one to follow, another guitar, anyone else
NOBODY = -100                          # the string of a note that teaches nothing


def fold(artist):
    return int(hashlib.md5(artist.encode()).hexdigest(), 16) % FOLDS


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that was not trained on this artist."""
    return data / f"strings-fold{fold(artist)}.pt"


def parts(song):
    """(fold, guitars, other players) of a song's tab. A guitar is (its notes, semitones it is tuned from
    standard), in standard tuning or all strings alike; notes are rows of start, string, pitch, length."""
    tab, guitars, others = tabs.read(catalog.tab_of(song.id)), [], []
    for t in tab.tracks:
        if not t.notes or not any(t.tuning):
            continue
        off = set(np.subtract(t.tuning, tabs.STANDARD)) if len(t.tuning) == 6 else ()
        if t.program in range(24, 32) and len(off) == 1 and len(t.notes) >= 100:
            rows = {(n.start, n.string, tabs.STANDARD[n.string] + n.fret, n.end - n.start) for n in t.notes if n.fret <= fingering.FRETS}
            if len(rows) >= 100:  # a part above the neck leaves none
                guitars.append((np.array(sorted(rows)), int(off.pop()) + t.capo))
        else:
            others.append(np.array(sorted({(n.start, -1, n.midi, n.end - n.start) for n in t.notes})))
    return fold(song.artist), guitars, others


def heard(song):
    """(fold, starts, pitches, lengths, ear costs, strings, scored) of the engine's notes of a recording, the
    strings from the main guitar of the tab (NOBODY: not its note); None if the tab can't tell."""
    import torch
    from . import run, score
    torch.set_num_threads(1)
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or len(main.tuning) != 6 or len(set(np.subtract(main.tuning, tabs.STANDARD))) > 1:
        return None
    found = [n for n in run.analyze(song.id, {"clues": "1", "key": "rules"}).get("heard", ())
             if tabs.STANDARD[0] <= n["pitch"] <= tabs.STANDARD[-1] + MAX_FRET]
    strings = np.full(len(found), NOBODY)
    place = {id(n): i for i, n in enumerate(found)}
    for note, ours in score.match(fit, main.notes, found):
        if ours["pitch"] >= tabs.STANDARD[note.string]:
            strings[place[id(ours)]] = note.string
    if (strings >= 0).sum() < 20:
        return None
    start, end, pitch = (np.array([n[k] for n in found]) for k in ("start", "end", "pitch"))
    return (fold(song.artist), start, pitch, end - start, np.array([n["heard"] for n in found]), strings,
            tuple(main.tuning) == tabs.STANDARD and not main.capo)


def sounds(recordings):
    """What FretNet makes of the notes of a pitch on a string: {(pitch, string): [a song's costs, ...]}."""
    out = {}
    for _, _, pitch, _, ear, string, _ in recordings:
        for p, s in set(zip(pitch.tolist(), string.tolist())):
            of = ear[(pitch == p) & (string == s)]
            if len(of) >= 3:
                out.setdefault((p, s), []).append(of)
    return out


def band(song, rng, bank):
    """Practice made from a tab: (starts, pitches, lengths, ear costs, strings) of half a minute or so of one
    guitar as a transcriber might give it, the others in between."""
    _, guitars, others = song
    k = rng.integers(len(guitars))
    own, tuned = guitars[k]
    t = own[rng.integers(max(len(own) - LENGTH // 2, 1)), 0]
    until, rows = t + rng.uniform(25, 60), []

    def add(notes, who, missing, up=0):
        notes = notes[(notes[:, 0] >= t) & (notes[:, 0] < until)]
        notes = notes[rng.random(len(notes)) >= missing]
        rows.append(np.c_[notes[:, :2], notes[:, 2] + up, notes[:, 3], np.full(len(notes), who)])

    add(own, GUITARIST, rng.uniform(0, 0.6))
    for j, (notes, theirs) in enumerate(guitars):
        if j != k and rng.random() < 0.6:
            add(notes, GUITAR, rng.uniform(0.1, 0.9), theirs - tuned)
    for notes in others:
        if rng.random() < 0.6:
            add(notes, OTHER, rng.uniform(0.3, 0.95), -tuned)
    x = np.concatenate(rows)
    false = x[rng.integers(len(x), size=int(rng.uniform(0, 0.35) * len(x)))] if len(x) else x
    x = np.concatenate([x, np.c_[false[:, 0], np.full(len(false), -1), false[:, 2] + rng.choice(WRONG, len(false)),
                                 false[:, 3], np.full(len(false), OTHER)]])
    x = x[(x[:, 2] >= fingering.LOWEST) & (x[:, 2] <= 86)]
    if len(x) < 20:
        return band(song, rng, bank)
    start, string, pitch, length, who = x.T
    start, length = start + rng.normal(0, 0.01, len(x)), length * rng.uniform(0.4, 1.1, len(x))
    pitch = pitch.astype(int)
    string = np.where(pitch >= np.array(tabs.STANDARD)[string.astype(int).clip(0)], string, -1).astype(int)
    ear, donor = np.full((len(x), 6), fingering.FAINT), {}
    for i, (p, s) in enumerate(zip(pitch.tolist(), string.tolist())):
        songs = bank.get((p, s if s >= 0 else NOBODY)) or bank.get((p, NOBODY))
        if songs:  # one real song lends all of a pitch's sounds: its mistakes come together
            of = donor.setdefault((p, s), songs[rng.integers(len(songs))])
            ear[i] = of[rng.integers(len(of))]
    return start, pitch, length, ear, np.where((who > OTHER) & (string >= 0), string, NOBODY)


def train(songs, recordings, steps=STEPS, seed=0):
    import torch
    torch.manual_seed(seed)
    rng, net, bank = np.random.default_rng(seed), fingering.build(), sounds(recordings)
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, 4e-3, total_steps=steps)
    share = np.sqrt([sum(len(n) for n, _ in s[1]) for s in songs])
    for _ in range(steps):
        whole = np.zeros((BATCH, LENGTH, 3), np.int64)
        real = np.zeros((BATCH, LENGTH, 16), np.float32)
        want = np.full((BATCH, LENGTH), NOBODY)
        for i in range(BATCH):
            if rng.random() < REAL:
                start, pitch, length, ear, string = recordings[rng.integers(len(recordings))][1:6]
            else:
                start, pitch, length, ear, string = band(songs[rng.choice(len(songs), p=share / share.sum())], rng, bank)
            order = fingering.in_order(start, pitch)
            ear = fingering.ears(ear, pitch)[order] if rng.random() < 0.9 else None
            a = rng.integers(max(len(order) - LENGTH, 0) + 1)
            keep = np.arange(a, min(a + LENGTH, len(order)))
            keep = keep[rng.random(len(keep)) >= rng.uniform(0, 0.2)]
            at = order[keep]
            w, r = fingering.inputs(start[at], pitch[at], length[at], None if ear is None else ear[keep])
            whole[i, :len(at)], real[i, :len(at)], want[i, :len(at)] = w, r, string[at]
        loss = torch.nn.functional.cross_entropy(net(torch.from_numpy(whole), torch.from_numpy(real)).reshape(-1, 6),
                                                 torch.from_numpy(want).reshape(-1), ignore_index=NOBODY)
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        pace.step()
    return net.eval()


def right(net, recording):
    """The share of the main guitar's notes that the network puts on the right string."""
    _, start, pitch, length, ear, string, _ = recording
    notes = [{"start": s, "end": s + d, "pitch": int(p)} for s, p, d in zip(start, pitch, length)]
    return float((fingering.string_costs(notes, net, ear).argmin(1) == string)[string >= 0].mean())


def check(job):
    import torch
    torch.set_num_threads(1)
    k, songs, recordings = job
    net = train([s for s in songs if s[0] != k], [r for r in recordings if r[0] != k])
    return [right(net, r) for r in recordings if r[0] == k and r[-1]], net.state_dict()


def _heard(song):
    try:
        return heard(song)
    except Exception as e:  # one song's missing file must not cost the others
        print(f"!! {song.id}: {e!r}"[:200], flush=True)


def main():
    import torch

    from . import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    args = ap.parse_args()
    known = [s for s in catalog.load() if s.split == "tuning" and catalog.tab_of(s.id)]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        songs = [p for p in pool.map(parts, known) if p[1]]
        recordings = [r for r in pool.map(_heard, [s for s in known if (run.RUNS / s.id / "timing.npz").exists()], chunksize=1) if r]
        print(f"{len(songs)} tabs, {len(recordings)} recordings", flush=True)
        if not args.save:
            done = pool.map(check, [(k, songs, recordings) for k in range(FOLDS)], chunksize=1)
    if args.save:
        torch.save({k: v.half() for k, v in train(songs, recordings).state_dict().items()}, fingering.WEIGHTS)
        return print("wrote", fingering.WEIGHTS)
    scores = [r for rows, _ in done for r in rows]
    print(f"right string, artists not trained on: {100 * np.mean(scores):.1f}% of the main guitar's notes ({len(scores)} recordings)")
    for k, (_, state) in enumerate(done):
        torch.save(state, catalog.DATA / f"strings-fold{k}.pt")  # for scoring the engine without having seen the artist


if __name__ == "__main__":
    main()
