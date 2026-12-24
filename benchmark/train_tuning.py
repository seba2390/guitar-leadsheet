"""Train the app's tuning finder (leadsheet/tuningfinder.py): on SynthTab's guitars, then on the train songs.

    python -m benchmark.train_tuning            five-fold check, by artist: how often is the tuning right?
    python -m benchmark.train_tuning --save     learn from all of them and write leadsheet/data/tuning.npz

Every guitar is moved up or down at random, so that no pitch is more common in itself. Our own songs, moved in
the same way, then show it what real recordings sound like. Run it after benchmark.synthtab, and after
benchmark.run has heard the songs and benchmark.train_notes has made its five models; validation and test songs
are never opened. It takes a few minutes with a graphics card.
"""
import argparse
import multiprocessing

import numpy as np

from leadsheet import tuning, tuningfinder as finder
from leadsheet.tuning import STANDARD

from . import catalog, score, synthtab, tabs
from .train_fingering import FOLDS, fold

HIDDEN, DROP, BATCH = 512, 0.3, 1024
STEPS, PACE = 8000, 2e-3               # on SynthTab
OURS, OUR_STEPS, OUR_PACE = 0.5, 1000, 2e-4  # the share of our songs in what follows
VIEWS, PIECES = 4, 12                  # how often each guitar of SynthTab is heard, and how many parts of our songs
DROP_D = (38, *STANDARD[1:])
OPENS = [g.open for _, _, g in finder.GUITARS]


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that never learned from this artist."""
    return data / f"tuning-fold{fold(artist)}.npz"


def look(song):
    """What the engine hears in a song: {"fold", "opens": what the tab's strings sound, and with and without
    MuScriptor "heard": [(notes, own?, anyone's?, chords)]}; None if its tab has no guitar with six strings."""
    from . import run
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or not main.notes or len(main.tuning) != 6:
        return None
    everyone = [n for t in tab.tracks if any(t.tuning) for n in t.notes]
    out = {"fold": fold(song.artist), "opens": score.opens(main), "heard": []}
    for second in ("off", "on"):
        seen, real = [], finder.find
        finder.find = lambda notes, segments, _=None: seen.append((notes, segments)) or tuning.Guitar()
        try:
            run.analyze(song.id, {"key": "rules", "second": second, "hand_model": "none", "voicing": "library",
                                  "note_model": str(run.unseen(song.artist)["note_model"])})
        finally:
            finder.find = real
        notes, segments = seen[0]
        index, marks = {id(n): i for i, n in enumerate(notes)}, []
        for of in (main.notes, everyone):
            hit = np.zeros(len(notes), bool)
            hit[[index[id(n)] for _, n in score.match(run.heard_when(song.id, fit), of, notes)]] = True
            marks.append(hit)
        rows = np.array([(n["start"], n["end"], n["pitch"], n["conf"]) for n in notes])
        out["heard"].append((rows, *marks, finder.kinds(segments)))
    return out


def held_chords(guitar, start, end):
    """finder.kinds of a guitar's own notes, two seconds at a time: the triad that fits each part best."""
    rows = guitar[(guitar[:, 0] >= start) & (guitar[:, 0] < end)]
    part = ((rows[:, 0] - start) / 2).astype(int)
    heard = np.zeros((part.max(initial=0) + 1, 12))
    np.add.at(heard, (part, rows[:, 2].astype(int) % 12), np.minimum(rows[:, 3], 2))
    heard /= np.maximum(heard.max(1, keepdims=True), 1e-6)
    steps = np.array([[(p - r) % 12 for p in range(12)] for r in range(12)])
    fits = np.stack([heard @ (np.isin(steps, triad) * 1.8 - 0.8).T for triad in ((0, 4, 7), (0, 3, 7), (0, 7))], 2)
    fits[:, :, 2] += 0.3
    best = fits.reshape(len(heard), -1).argmax(1)
    out = np.bincount(best[heard.any(1)], minlength=36).reshape(12, 3).astype(np.float32)
    return out / max(out.sum(), 1)


def practice(job):
    """[(finder.pitches, finder.kinds, drop tuning?)] of a song of SynthTab, each guitar heard VIEWS times."""
    seed, song, heard = job
    rng, out = np.random.default_rng(seed), []
    for k, (notes, _, strings) in enumerate(song[1]):
        if strings not in (STANDARD, DROP_D):
            continue
        for _ in range(VIEWS):
            start = notes[0, 0] + rng.random() * 0.7 * max(notes[-1, 0] - notes[0, 0] - 60, 0)
            end = start + rng.uniform(60, 300)
            rows = heard(rng, song, k, start, end)
            if (rows[:, 4] >= 0).sum() >= finder.FEW:
                out.append((finder.pitches(rows), held_chords(notes, start, end), strings == DROP_D))
    return out


def practised(songs, heard, jobs):
    with multiprocessing.Pool(jobs) as pool:
        found = sum(pool.imap(practice, ((i, s, heard) for i, s in enumerate(songs)), chunksize=50), [])
    return tuple(np.stack([f[k] for f in found]) for k in range(3))


def of_ours(songs):
    """The same of our recordings, whole and in parts, as if in standard or drop D tuning."""
    out = []
    for s in songs:
        if s["opens"] not in OPENS:
            continue
        kind, by, _ = finder.GUITARS[OPENS.index(s["opens"])]
        rng = np.random.default_rng(len(out))
        for rows, _, _, chords in s["heard"]:
            rows, long = rows - (0, 0, by, 0), rows[:, 1].max()
            for i in range(1 + PIECES):
                start = rng.uniform(0, 0.6) * long if i else 0
                part = rows[(rows[:, 0] >= start) & (rows[:, 0] < start + (rng.uniform(0.3, 0.7) if i else 1) * long)]
                if len(part) >= finder.FEW:
                    out.append((finder.pitches(part), np.roll(chords, -by, 0), kind == "drop"))
    return tuple(np.stack([f[k] for f in out]) for k in range(3))


def build():
    from torch import nn
    layer = lambda a, b: (nn.Linear(a, b), nn.GELU(), nn.Dropout(DROP))
    return nn.Sequential(*layer(2 * len(finder.SURE) * finder.PITCHES + 36, HIDDEN), *layer(HIDDEN, HIDDEN), nn.Linear(HIDDEN, len(OPENS)))


def moved(torch, heard, chords, drop):
    """A batch with every guitar moved at random and its chords partly misheard, and the places of their tunings."""
    n, device = len(heard), heard.device
    by = torch.randint(finder.LOWEST, finder.HIGHEST + 1, (n,), device=device)
    some = lambda *shape: torch.rand(n, *shape, device=device)
    wrong = sum(w * chords.roll(k, 1) for k, w in ((7, 0.4), (5, 0.3), (9, 0.15), (3, 0.15)))
    share = 0.35 * some(1, 1)
    chords = (chords * (1 - share) + share * wrong * 2 * some(12, 3)) * (some(12, 3) > 0.05)
    mixed = 0.3 * some(1)
    chords = torch.stack([chords[..., 0] * (1 - mixed) + mixed * chords[..., 1],
                          chords[..., 1] * (1 - mixed) + mixed * chords[..., 0], chords[..., 2]], -1) * (some(1, 1) > 0.1)
    chords = chords / chords.sum((1, 2), keepdim=True).clamp_min(1e-6)
    chords = chords.gather(1, ((torch.arange(12, device=device) - by[:, None]) % 12)[..., None].expand(-1, -1, 3))
    at = torch.arange(finder.PITCHES, device=device) - by[:, None]
    inside = (at >= 0) & (at < finder.PITCHES)
    heard = heard * torch.exp(0.25 * torch.randn(n, 1, finder.PITCHES, device=device))
    heard = heard.gather(2, at.clamp(0, finder.PITCHES - 1)[:, None].expand(-1, heard.shape[1], -1)) * inside[:, None]
    return torch.cat([heard.flatten(1), chords.flatten(1)], 1).sqrt(), by - finder.LOWEST + drop * (finder.HIGHEST - finder.LOWEST + 1)


def train(sets, shares, steps, pace, net=None, seed=0):
    """`sets`: practice from several places, `shares`: how much of each batch comes from each."""
    import torch
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = [[torch.tensor(x, device=device) for x in (a, b, c.astype(np.int64))] for a, b, c in sets]
    new = build().to(device)
    if net is not None:
        new.load_state_dict(net.state_dict())
    best = torch.optim.AdamW(new.parameters(), pace, weight_decay=0.03)
    speed = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps)
    for _ in range(steps):
        picks = [torch.randint(len(s[0]), (round(BATCH * share),), device=device) for s, share in zip(sets, shares)]
        x, want = moved(torch, *(torch.cat([s[k][at] for s, at in zip(sets, picks)]) for k in range(3)))
        loss = torch.nn.functional.cross_entropy(new(x), want)
        best.zero_grad()
        loss.backward()
        best.step()
        speed.step()
    return new.eval()


def arrays(net):
    layers = [m for m in net.cpu() if hasattr(m, "weight")]
    return {f"{n}{k}": getattr(m, w).detach().numpy().astype(np.float16)
            for k, m in enumerate(layers) for n, w in (("w", "weight"), ("b", "bias"))}


def _look(song):
    try:
        return look(song)
    except Exception as e:  # one song's missing file must not cost the others
        print(f"!! {song.id}: {e!r}"[:200], flush=True)


def main():
    from . import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()
    known = [s for s in catalog.train_songs() if (run.RUNS / s.id / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        songs = [s for s in pool.map(_look, known, chunksize=1) if s]
    many = synthtab.songs()
    learn = lambda ours: train([made, of_ours(ours)], [1 - OURS, OURS], OUR_STEPS, OUR_PACE, first)
    made = practised(many, synthtab.Heard([(rows[:, 3], own, anyone) for s in songs for rows, own, anyone, _ in s["heard"]]), args.jobs)
    first = train([made], [1], STEPS, PACE)
    print(f"{len(songs)} songs, {len(made[0])} guitars of SynthTab's", flush=True)
    if args.save:
        np.savez_compressed(finder.WEIGHTS, **arrays(learn(songs)))
        catalog.keep_learned("tuning_model", known)
        return print("wrote", finder.WEIGHTS)
    right, strings = {}, {}
    for k in range(FOLDS):
        model = arrays(learn([s for s in songs if s["fold"] != k]))
        np.savez_compressed(catalog.DATA / f"tuning-fold{k}.npz", **model)  # for scoring the engine without having seen the artist
        for s in (s for s in songs if s["fold"] == k):
            for on, (rows, _, _, chords) in enumerate(s["heard"]):
                got = OPENS[int(finder.chances(finder.pitches(rows), chords, model).argmax())]
                right.setdefault(on, []).append(got == s["opens"])
                strings.setdefault(on, []).append(np.mean(np.array(got) == s["opens"]))
    for on, name in enumerate(("without", "with")):
        print(f"artists not learned from, {name} MuScriptor: tuning right {100 * np.mean(right[on]):.1f}%, strings {100 * np.mean(strings[on]):.1f}%")
    print(f"always standard: {100 * np.mean([s['opens'] == STANDARD for s in songs]):.1f}%")


if __name__ == "__main__":
    main()
