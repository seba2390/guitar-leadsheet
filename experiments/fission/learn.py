"""Does the note chooser gain when it learns from Stem Fission's stems too? Five folds by artist, whole train songs only; the control
learns the same way from the same songs, so only what it hears differs. On the processor, from what `replay` has cached.

python -m experiments.fission.learn NAME [NAME ...] [--ways WAY ...] [--seeds 2]"""
import argparse
import multiprocessing
import pickle
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score, tabs
from benchmark.admission.isolated import who
from leadsheet.notes import notechooser
from models.notes import train
from .replay import maps


def look(job):
    """For each way of listening: the clues of every note heard, and which are played."""
    song, names = job
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    if tight < score.TIGHT or main is None or not main.notes:
        return None
    seen = []
    with patch.object(notechooser, "choose", lambda *heard, **_: seen.append(heard) or []):
        run.analyze(song.id, {"key": "rules", "tuning_ear": "off", "second": "off", "fretnet": "off", "tuning": "standard", "capo": "0",
                              "chord_names": "rules", "tempo_choice": "off"})
    net, band, _, beats, places, alone, *_ = seen[0]
    when, root = run.heard_when(song.id, fit), run.folder(song.id)
    cents = int((root / "cents.txt").read_text())
    played = [n for t in tab.tracks if any(t.tuning) and not train.re.search(score.VOICE, t.name, train.re.I) for n in t.notes]
    ways = {"demucs": (net, band, alone, None)}
    for name in names:
        folder = root / "fission" / name / "runs"
        chain = maps(folder / "chain", cents)[2]
        ways[name] = (net, band, chain, None)
        ways[f"{name}+demucs"] = (net, band, alone, chain)
        if (folder / "other" / "ready").exists():
            wide = maps(folder / "other", cents)
            ways[f"{name} wide+demucs"] = (wide[0], wide[1], alone, chain)
    out = {}
    for way, (net, band, first, more) in ways.items():
        notes, theirs = notechooser.heard_by_all(net, band, None)
        x = notechooser.clues(notes, net, band, None, theirs, beats, places, first)
        if more is not None:
            start, pitch = np.array([n["start"] for n in notes]), np.array([n["pitch"] for n in notes])
            x = np.hstack([x, np.stack(notechooser._by_itself(start, pitch, *more), 1).astype(np.float32)])
        index, marks = {id(n): i for i, n in enumerate(notes)}, np.zeros((2, len(notes)), bool)
        for hit, of in zip(marks, (played, main.notes)):
            hit[[index[id(n)] for _, n in score.match(when, of, notes)]] = True
        out[way] = SimpleNamespace(fold=train.fold(song.artist), x=x, notes=[{k: n[k] for k in ("start", "pitch")} for n in notes],
                                   beats=np.asarray(beats), places=np.asarray(places), inside=run.taught(tab, when, [n["start"] for n in notes]),
                                   anyone=marks[0], own=marks[1], total=len(main.notes), artist=who(song.artist), id=song.id)
    return out


def learn(job):
    rows, songs, seed = job
    from sklearn.ensemble import HistGradientBoostingClassifier
    with patch("sklearn.ensemble.HistGradientBoostingClassifier", lambda **k: HistGradientBoostingClassifier(**{**k, "random_state": seed})):
        return train.learn(rows, songs)


def measure(s, p, keep):
    chosen = (p > keep) & s.inside
    right, own, found = s.anyone[chosen].mean() if chosen.any() else 0., s.own[chosen].mean() if chosen.any() else 0., s.own[chosen].sum() / s.total
    f = lambda a, b: 2 * a * b / (a + b) if a + b else 0.
    return 100 * np.array([right, found, f(right, found), f(own, found)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--ways", nargs="+", help="only these ways of listening, besides demucs")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    spawn, kept = multiprocessing.get_context("spawn"), catalog.DATA / f"fission-clues-{'-'.join(a.names)}.pkl"
    with spawn.Pool(a.jobs, run._start, (spawn.Semaphore(1),)) as pool:
        if not kept.exists():
            found = [x for x in pool.map(look, [(s, a.names) for s in catalog.train_songs()], chunksize=1) if x]
            kept.write_bytes(pickle.dumps(found))
        found, start = pickle.loads(kept.read_bytes()), perf_counter()
        ways, got = [w for w in found[0] if w == "demucs" or not a.ways or w in a.ways], {}

        def one(job):  # the ways side by side: `teach` itself waits for its first looks
            way, seed = job
            seeded = SimpleNamespace(map=lambda f, jobs, chunksize=1: pool.map(learn, [(*j, seed) for j in jobs], chunksize=1))
            done = [(s, p2) for s, _, p2 in train.teach([x[way] for x in found], seeded)[1]]
            print(way, seed, f"{perf_counter() - start:.0f}s", flush=True)
            return done
        jobs = [(w, k) for k in range(a.seeds) for w in ways]
        with ThreadPoolExecutor(len(jobs)) as threads:
            got = dict(zip(jobs, threads.map(one, jobs)))
    rng = np.random.default_rng(17)
    print(len(found), "songs. Precision, recall, notes F, main F; change of notes F and main F over artists, 95% interval, up/down")
    for keep in (.24, .28, .32):
        base = np.mean([[measure(s, p, keep) for s, p in got["demucs", k]] for k in range(a.seeds)], 0)
        for way in ways:
            each = [np.array([measure(s, p, keep) for s, p in got[way, k]]) for k in range(a.seeds)]
            v = np.mean(each, 0)
            line = f"{keep} {way:22s}" + " ".join(f"{x:5.1f}" for x in v.mean(0)) + "  seeds " + " ".join(f"{e.mean(0)[2]:.1f}" for e in each)
            for m in (2, 3):
                by = {}
                for x, d in zip(found, v[:, m] - base[:, m]):
                    by.setdefault(x["demucs"].artist, []).append(d)
                d = np.array([np.mean(x) for x in by.values()])
                lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
                line += f" | {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}] {sum(d > 0)}/{sum(d < 0)}"
            print(line)
