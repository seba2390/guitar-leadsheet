"""Train the app's fingering model (leadsheet/guitar/fingering.py) on SynthTab's tabs, then on the tabs and recordings of the train songs.

    python -m models.fingering.train            five-fold check, by artist: how often is the string right?
    python -m models.fingering.train --save     the same, and train on all of them and write leadsheet/data/fingering.pt

It first learns how guitarists play from SynthTab's guitars, without any sound. What the model gets in the
app is not one guitarist's notes: two thirds are other players' or wrong. So part of what it then learns from
is the engine's own notes of the recordings, with and without MuScriptor's help, on the strings the tab gives
them; the rest is the tabs' guitars with the tab's other players mixed in, notes left out and false ones added,
each with the sound of a real note of that pitch on that string.
Run it after models.common.synthtab, and after benchmark.run has heard the songs and models.notes has made its five
models; validation and test songs are never opened. It takes ten minutes with a graphics card,
less with --at-once 6 when there is room on it.
"""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmark import catalog, tabs
from leadsheet.guitar import fingering
from leadsheet.guitar.tab import MAX_FRET
from leadsheet.guitar.tuning import Guitar
from ..common import synthtab
from ..common.folds import FOLDS, fold, held_artist

LENGTH = 256
FIRST = {"steps": 3000, "batch": 48, "pace": 1e-3}  # on SynthTab
THEN = {"steps": 500, "batch": 32, "pace": 3e-4}    # on our songs
WORKERS = 8                            # processes that make up the practice
REAL = 0.5                             # the share of the practice taken from recordings
WRONG = [-12, 12, 7, -5, 3, -2, 2, 5]  # semitones a transcriber's false notes lie from true ones
GUITARIST, GUITAR, OTHER = 2, 1, 0     # who plays a note: the one to follow, another guitar, anyone else
NOBODY = -100                          # the string of a note that teaches nothing


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that was not trained on this artist."""
    return data / f"strings-fold{fold(artist)}.pt"


def parts(song):
    """(fold, guitars, other players) of a song's tab. A guitar is (its notes, semitones it is moved from
    standard tuning, its open strings without that: `Guitar`), a note a row of start, string, pitch (where
    the guitar would sound it unmoved) and length."""
    tab, guitars, others = catalog.read_tab(song.id), [], []
    for t in tab.tracks:
        if not t.notes or not any(t.tuning):
            continue
        if t.program in range(24, 32) and len(t.tuning) == 6 and len(t.notes) >= 100:
            guitar = Guitar(tuple(p + t.capo for p in t.tuning), t.capo)
            rows = {(n.start, n.string, guitar.strings[n.string] + n.fret, n.end - n.start) for n in t.notes if n.fret <= fingering.FRETS}
            if len(rows) >= 100:  # a part above the neck leaves none
                guitars.append((np.array(sorted(rows)), guitar.by, guitar.strings))
        else:
            others.append(np.array(sorted({(n.start, -1, n.midi, n.end - n.start) for n in t.notes})))
    return fold(song.artist), guitars, others


def heard(song, second, held=None):
    """(fold, starts, pitches, lengths, ear costs, strings, open strings) of the engine's notes of a recording,
    with or without MuScriptor's help (`second`: on or off); the pitches as in `parts`, the strings from the
    main guitar of the tab (NOBODY: not its note); None if the tab can't tell."""
    import torch
    from benchmark import run, score
    torch.set_num_threads(1)
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or len(main.tuning) != 6:
        return None
    guitar = Guitar(score.opens(main), main.capo)
    models = run.unseen(held or song.artist)
    found = [n for n in run.analyze(song.id, {"clues": "1", "key": "rules", "hand_model": "none", "second": second, **run.known(tab),
                                             "string_model": "off", "tempo_choice": "off", "tuning_ear": "off",
                                             "note_model": models["note_model"], "chord_model": models["chord_model"]}).get("heard", ())
             if min(guitar.open) <= n["pitch"] <= max(guitar.open) + MAX_FRET]
    if tab.spans is not None:
        inside = run.taught(tab, fit, [n["start"] for n in found])
        found = [n for n, keep in zip(found, inside) if keep]
    strings = np.full(len(found), NOBODY)
    place = {id(n): i for i, n in enumerate(found)}
    for note, ours in score.match(fit, main.notes, found):
        if ours["pitch"] >= guitar.open[note.string]:
            strings[place[id(ours)]] = note.string
    if (strings >= 0).sum() < 20:
        return None
    start, end, pitch = (np.array([n[k] for n in found]) for k in ("start", "end", "pitch"))
    return fold(song.artist), start, pitch - guitar.by, end - start, np.array([n["heard"] for n in found]), strings, guitar.strings


def sounds(recordings):
    """What FretNet makes of the notes of a pitch on a string: {(pitch, string): [a song's costs, ...]}."""
    out = {}
    for _, _, pitch, _, ear, string, _ in recordings:
        for p, s in set(zip(pitch.tolist(), string.tolist())):
            of = ear[(pitch == p) & (string == s)]
            if len(of) >= 3:
                out.setdefault((p, s), []).append(of)
    return out


def band(song, rng, bank, whose=False):
    """Practice made from a tab: (starts, pitches, lengths, ear costs, strings, open strings) of half a minute or so of one
    guitar as a transcriber might give it, the others in between. `whose`: and who plays each."""
    _, guitars, others = song
    k = rng.integers(len(guitars))
    own, tuned, opens = guitars[k]
    t = own[rng.integers(max(len(own) - LENGTH // 2, 1)), 0]
    until, rows = t + rng.uniform(25, 60), []

    def add(notes, who, missing, up=0):
        notes = notes[(notes[:, 0] >= t) & (notes[:, 0] < until)]
        notes = notes[rng.random(len(notes)) >= missing]
        rows.append(np.c_[notes[:, :2], notes[:, 2] + up, notes[:, 3], np.full(len(notes), who)])

    add(own, GUITARIST, rng.uniform(0, 0.6))
    for j, (notes, theirs, _) in enumerate(guitars):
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
        return band(song, rng, bank, whose)
    start, string, pitch, length, who = x.T
    start, length = start + rng.normal(0, 0.01, len(x)), length * rng.uniform(0.4, 1.1, len(x))
    pitch = pitch.astype(int)
    string = np.where(pitch >= np.array(opens)[string.astype(int).clip(0)], string, -1).astype(int)
    ear, donor = np.full((len(x), 6), fingering.FAINT), {}
    for i, (p, s) in enumerate(zip(pitch.tolist(), string.tolist())):
        songs = bank.get((p, s if s >= 0 else NOBODY)) or bank.get((p, NOBODY))
        if songs:  # one real song lends all of a pitch's sounds: its mistakes come together
            of = donor.setdefault((p, s), songs[rng.integers(len(songs))])
            ear[i] = of[rng.integers(len(of))]
    out = start, pitch, length, ear, np.where((who > OTHER) & (string >= 0), string, NOBODY), opens
    return (*out, who) if whose else out


def practice(songs, recordings, batch, seed):
    """Batches without end: what fingering.build's network reads, and the strings. Without recordings there is no sound."""
    from torch.utils.data import get_worker_info
    rng, bank = np.random.default_rng([seed, get_worker_info().id]), sounds(recordings)
    song = synthtab.picker(songs, lambda s: sum(len(g[0]) for g in s[1]))
    while True:
        whole = np.zeros((batch, LENGTH, 3), np.int64)
        real = np.zeros((batch, LENGTH, 22), np.float32)
        want = np.full((batch, LENGTH), NOBODY)
        for i in range(batch):
            if recordings and rng.random() < REAL:
                start, pitch, length, ear, string, opens = recordings[rng.integers(len(recordings))][1:]
            else:
                start, pitch, length, ear, string, opens = band(song(rng), rng, bank)
            order = fingering.in_order(start, pitch)
            ear = fingering.ears(ear, pitch)[order] if recordings and rng.random() < 0.9 else None
            a = rng.integers(max(len(order) - LENGTH, 0) + 1)
            keep = np.arange(a, min(a + LENGTH, len(order)))
            keep = keep[rng.random(len(keep)) >= rng.uniform(0, 0.2)]
            at = order[keep]
            w, r = fingering.inputs(start[at], pitch[at], length[at], None if ear is None else ear[keep], opens)
            whole[i, :len(at)], real[i, :len(at)], want[i, :len(at)] = w, r, string[at]
        yield whole, real, want


def train(songs, recordings=(), before=None, steps=0, batch=0, pace=0.0, seed=0):
    """The network after `steps` more; `before`: what it knew, as a state_dict."""
    import torch

    class Practice(torch.utils.data.IterableDataset):
        def __iter__(self):
            return practice(songs, recordings, batch, seed)

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = fingering.build().to(device)
    if before:
        net.load_state_dict(before)
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=1e-2)
    speed = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps, pct_start=0.1)
    batches = iter(torch.utils.data.DataLoader(Practice(), batch_size=None, num_workers=WORKERS, prefetch_factor=4,
                                                   multiprocessing_context="fork"))
    for _ in range(steps):
        whole, real, want = (x.to(device) for x in next(batches))
        loss = torch.nn.functional.cross_entropy(net(whole, real).reshape(-1, 6), want.reshape(-1), ignore_index=NOBODY)
        best.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        best.step()
        speed.step()
    return net.cpu().eval()


def right(net, recording):
    """The share of the main guitar's notes that the network puts on the right string."""
    _, start, pitch, length, ear, string, opens = recording
    notes = [{"start": s, "end": s + d, "pitch": int(p)} for s, p, d in zip(start, pitch, length)]
    return float((fingering.string_costs(notes, net, ear, opens).argmin(1) == string)[string >= 0].mean())


def _first():
    return train(synthtab.songs(), **FIRST).state_dict()


def _then(job):
    """The network without fold `k`, written, and how it does on that fold's recordings; with no `k` the app's."""
    import torch
    k, songs, recordings, first = job
    if k is None:
        torch.save({k: v.half() for k, v in train(songs, recordings, first, **THEN).state_dict().items()}, fingering.WEIGHTS)
        return []
    net = train([s for s in songs if s[0] != k], [r for r in recordings if r[0] != k], first, **THEN, seed=k)
    torch.save(net.state_dict(), catalog.DATA / f"strings-fold{k}.pt")  # for scoring the engine without having seen the artist
    net = net.to("cuda" if torch.cuda.is_available() else "cpu")
    return [right(net, r) for r in recordings if r[0] == k]


def main():
    from benchmark import run
    from leadsheet.notes import muscriptor_notes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--at-once", type=int, default=1, metavar="N", help="networks trained side by side, some 2 GB of graphics memory each")
    args = ap.parse_args()
    known = [s for s in catalog.lessons() if catalog.read_tab(s.id)]
    folds = [*range(FOLDS), *([None] if args.save else [])]
    second_available = muscriptor_notes.available()
    jobs = [(s, second) for s in known if (run.folder(s.id) / "timing.npz").exists()
            for second in ("on", "off") if second == "off" or second_available or any(run.folder(s.id).rglob("feat_muscriptor.npz"))]
    spawn = multiprocessing.get_context("spawn")
    # not a Pool: these start processes of their own
    with ProcessPoolExecutor(args.at_once, mp_context=spawn) as nets:
        first = nets.submit(_first)
        with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
            songs = [p for p in pool.map(parts, known) if p[1]]
            recordings = {}
            for k in folds:
                artist = held_artist(known, k)
                rows = pool.starmap(heard, [(s, second, artist) for s, second in jobs], chunksize=1)
                recordings[k] = [r for r in rows if r]
                print(f"fold {k}: {len(songs)} tabs, {len(recordings[k])} recordings", flush=True)
        scores = sum(nets.map(_then, [(k, songs, recordings[k], first.result()) for k in folds]), [])
    print(f"right string, artists not trained on: {100 * np.mean(scores):.1f}% of the main guitar's notes ({len(scores)} recordings)")
    if args.save:
        catalog.keep_learned("hand_model", known)
        print("wrote", fingering.WEIGHTS)


if __name__ == "__main__":
    main()
