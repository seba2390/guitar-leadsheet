"""Learn to name chords (leadsheet/harmony/chordnamer.py) from the tabs of the train songs.

    python -m models.chords.train            five-fold check, by artist: how good are the names?
    python -m models.chords.train --save     learn from all of them and write leadsheet/data/chords.npz

Run it after benchmark.run has heard the songs; validation and test songs are never opened.
"""
import argparse
import multiprocessing

import mir_eval
import numpy as np

from benchmark import catalog, tabs
from leadsheet.harmony import chordnamer
from leadsheet.sound import pitch
from ..common.folds import FOLDS, fold

HIDDEN, DROP, UPDATES, NETS = 24, 0.5, 600, 3  # updates, not rounds: 12 rounds of 20 songs learn too little
ENOUGH = 60  # seconds of known chords from which a song counts fully
SIZE = len(chordnamer.NAMES)
HARTE = ["maj", "7", "maj7", "min", "min7", "sus4"]


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that did not learn from this artist."""
    return data / f"chords-fold{fold(artist)}.npz"


def place(label):
    """Where a tab's chord is in chordnamer.judge's table; -1: not known."""
    if label == "X":
        return -1
    root, tones, _ = mir_eval.chord.encode(label)
    if root < 0:
        return chordnamer.NONE
    kinds = [mir_eval.chord.encode("C:" + q)[1] for q in HARTE[:-1]]
    kind = next((k for k, t in enumerate(kinds) if (t == tones).all()), chordnamer.OTHER)
    return int(root) * SIZE + kind


def on_beats(known, intervals):
    """The place of the tab's chord on each beat: the one that fills most of it, -1 where none does."""
    out, starts, ends = [], np.array([k[0] for k in known]), np.array([k[1] for k in known])
    for a, b in intervals:
        over, share = np.minimum(b, ends) - np.maximum(a, starts), {}
        for i in np.flatnonzero(over > 0):
            p = place(known[i][2])
            share[p] = share.get(p, 0) + over[i]
        out.append(max(share, key=share.get) if share and sum(share.values()) > (b - a) / 2 else -1)
    return np.array(out)


def look(song):
    """What the engine hears in a song, beat by beat, with the tab's chords; None if it has none for sure."""
    from benchmark import run
    tab, fit, _ = run.lined_up(song.id)
    known = tabs.sure_chords(tab)
    if known is None:
        return None
    seen, real = {}, (chordnamer.hear, chordnamer.name)

    def hear(intervals, *rest):
        seen.update(real[0](intervals, *rest), intervals=intervals)
        return seen

    def name(heard, beat_pos, bpb, _=None):
        seen.update(pos=beat_pos, bpb=bpb)
        return [(None, None)] * len(beat_pos)

    chordnamer.hear, chordnamer.name = hear, name
    try:
        meta = run.analyze(song.id, {"key": "rules", "tuning_ear": "off", "notes": "merged", "tempo_choice": "off",
                                     "tuning": "standard", "capo": "0", "fretnet": "off"})["meta"]
    finally:
        chordnamer.hear, chordnamer.name = real
    if abs(meta["cents_off"]) >= pitch.MIN_CENTS:  # back to the recording's own clock
        seen["intervals"] = seen["intervals"] / pitch.speed(meta["cents_off"])
    known = [(max(float(fit(a)), 0.0), max(float(fit(b)), 0.0), x) for a, b, x in known]
    want = on_beats(known, seen["intervals"])
    long = float(seen["beats"][want >= 0].sum())
    seen.update(id=song.id, fold=fold(song.artist), want=want, weight=min(1.0, long / ENOUGH))  # a passage says less than a song
    return seen


def build(clues):
    import torch
    from torch import nn

    class Namer(nn.Module):
        """What chordnamer.judge computes, for one of its networks."""

        def __init__(self):
            super().__init__()
            self.first, self.near = nn.Linear(clues, HIDDEN), nn.Conv1d(HIDDEN, HIDDEN, 2 * chordnamer.REACH + 1,
                                                                       padding=chordnamer.REACH)
            self.mix, self.names, self.drop = nn.Linear(2 * HIDDEN, HIDDEN), nn.Linear(HIDDEN, SIZE + 1), nn.Dropout(DROP)

        def forward(self, x):
            first = self.drop(torch.relu(self.first(x)))
            near = self.drop(torch.relu(self.near(first.permute(1, 2, 0)))).permute(2, 0, 1)
            out = self.names(self.drop(torch.relu(self.mix(torch.cat([first, near], 2)))))
            return torch.log_softmax(torch.cat([out[:, :, :-1].flatten(1), out[:, :, -1].mean(1, keepdim=True)], 1), 1)

    return Namer()


def network(songs, seed):
    """One network's weights. Each song counts the same; a wrong root costs more than a wrong name."""
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng, net = np.random.default_rng(seed), build(songs[0]["x"].shape[2]).to(device)
    there = lambda x: torch.from_numpy(x).to(device)
    best = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
    rounds = -(-UPDATES // -(-len(songs) // 4))
    pace = torch.optim.lr_scheduler.OneCycleLR(best, 3e-3, total_steps=rounds * -(-len(songs) // 4))
    band = slice(songs[0]["x"].shape[2] - 55, songs[0]["x"].shape[2] - 18)  # MuScriptor's clues: not everyone has it
    for _ in range(rounds):
        order = rng.permutation(len(songs))
        for some in np.split(order, range(4, len(order), 4)):
            loss = 0
            for s in (songs[i] for i in some):
                ok = s["want"] >= 0
                if not ok.any():
                    continue
                x = s["x"].copy()
                if rng.random() < 0.3:
                    x[:, :, band] = 0
                out, want = net(there(x))[there(ok)], there(s["want"][ok])
                roots = torch.cat([out[:, :-1].reshape(-1, 12, SIZE).logsumexp(2), out[:, -1:]], 1)
                share = torch.tensor(s["beats"][ok] / s["beats"][ok].sum(), dtype=torch.float32, device=device)
                pick = lambda table, at: -(table.gather(1, at[:, None])[:, 0] * share).sum()
                loss = loss + (pick(out, want) + pick(roots, want // SIZE)) * s["weight"] / len(some)
            if not torch.is_tensor(loss):
                continue
            best.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            best.step()
            pace.step()
    kept = {k: v.cpu().numpy() for k, v in net.state_dict().items()}
    return {f"{ours}_{p[0]}": kept[f"{theirs}.{p}"] for ours, theirs in
            (("in", "first"), ("near", "near"), ("mix", "mix"), ("name", "names")) for p in ("weight", "bias")}


def learn(songs):
    nets = [network(songs, seed) for seed in range(NETS)]
    return {k: np.stack([n[k] for n in nets]).astype(np.float32) for k in nets[0]}


def right(song, path):
    """The share of the known beats with the right root, and of those with a plain name or a seventh,
    the right name."""
    known, named = song["want"] >= 0, (song["want"] >= 0) & (song["want"] % SIZE != chordnamer.OTHER)
    share = lambda same, of: np.average(same[of], weights=song["beats"][of]) if of.any() else np.nan
    return share(path // SIZE == song["want"] // SIZE, known), share(path == song["want"], named)


def check(job):
    k, songs, file = job
    model = learn([s for s in songs if s["fold"] != k])
    np.savez_compressed(file, **model)  # for scoring the engine without having seen the artist
    rows = []
    for s in (s for s in songs if s["fold"] == k):
        path = chordnamer.follow(chordnamer.judge(s["x"], model), s["pos"], s["bpb"])
        rows.append(right(s, chordnamer.with_sevenths(path, s)))
    return rows


def songs_with_chords():
    from benchmark import run
    return [s for s in catalog.lessons() if "chords" not in s.unscored.split()
            and (run.folder(s.id) / "timing.npz").exists()]


def main():
    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        known = songs_with_chords()
        songs = [s for s in pool.map(look, known, chunksize=1) if s]
    if args.save:
        np.savez_compressed(chordnamer.WEIGHTS, **learn(songs))
        catalog.keep_learned("chord_model", known)
        return print(f"learned from {len(songs)} songs, wrote", chordnamer.WEIGHTS)
    with spawn.Pool(FOLDS) as pool:
        rows = sum(pool.map(check, [(k, songs, catalog.DATA / f"chords-fold{k}.npz") for k in range(FOLDS)], chunksize=1), [])
    a, b = 100 * np.nanmean(rows, 0)
    print(f"artists not learned from, {len(songs)} songs: right root {a:.1f}% of the time, right name {b:.1f}%")


if __name__ == "__main__":
    main()
