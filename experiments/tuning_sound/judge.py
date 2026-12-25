"""Can the string network tell the right tuning from the wrong ones? Nothing is trained but how much its answers count.

For each train song: the ten tunings today's finder likes best, and the tab's own. Under each of them the notes are placed as the
engine does it, and the listeners and the reader say what they hear. If the tuning is right, that should agree. All networks are
the ones that never heard the artist.

python -m experiments.tuning_sound.judge hear SONGS.txt     # on a graphics card, after benchmark.run has heard the songs
python -m experiments.tuning_sound.judge tell"""
import argparse
import os
import pickle
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.guitar import reader, stringnet, stretch, tab, tuningfinder
from leadsheet.guitar.tuning import STANDARD, Guitar

OUT = catalog.DATA / "judge"
BEST = 10
SIGNS = ("easy", "unplayable", "heard there", "beyond habit there", "beyond habit, low strings", "sure", "reader there",
         "reader sure", "reader beyond habit", "open strings", "low open")


class Enough(Exception):
    pass


def judged(notes, inputs, guitar, options, frets, trained, where):
    """What the networks make of the song if this were the guitar: one number for each of SIGNS."""
    from leadsheet import engine
    pitch = np.array([n["pitch"] for n in notes])
    fret = pitch[:, None] - np.array(guitar.open)
    can = (fret >= 0) & (fret <= tab.MAX_FRET)
    rows = np.flatnonzero(can.any(1))
    if len(rows) < 20:
        return None
    fretted = guitar.fretted(notes)
    costs = engine._string_costs(fretted, guitar.frets(frets), options, guitar.strings)
    placed = {(n["start"], n["pitch"]): n["string"] for n in tab.place(fretted, costs, guitar.strings)}
    at = np.array([placed.get((n["start"], n["pitch"]), -1) for n in fretted])
    d = {k: v[rows] for k, v in inputs.items()}
    d.update(opens=np.array(guitar.open), engine=costs[rows])
    listeners, _, usual, readers = trained
    x, every = stringnet.inputs(d), np.arange(len(rows))
    plain, *answers = [stringnet.logs(np.mean([stringnet.says(net, x, every) for net in group], 0)) for group in listeners]
    read = np.mean([reader.says(net, reader.in_order(d, *reader.kinds(d, plain, answers, usual)), where)[0] for net in readers], 0)
    can, fret, at = can[rows], fret[rows], at[rows]
    norm = lambda a: np.clip(stringnet.logs(np.where(can, a, -60)), -8, 0)
    plain, heard, read = norm(plain), norm(np.mean(answers, 0)), norm(read)
    choice, i = (can.sum(1) > 1) & (at >= 0), np.maximum(at, 0)
    pick = lambda a: a[every, i]
    mean = lambda a, k: float(a[k].mean()) if k.any() else 0.0
    low, is_open = choice & (d["pitch"] < guitar.open[2] + 3), fret == 0
    ring = is_open.any(1) & (can.sum(1) > 1)
    of_open = lambda a: (a * is_open).sum(1)
    return [-mean(np.minimum(costs[rows], 60)[every, i], at >= 0), -1 + len(rows) / len(notes), mean(pick(heard), choice),
            mean(pick(heard - plain), choice), mean(pick(heard - plain), low), mean(heard.max(1), choice), mean(pick(read), choice),
            mean(read.max(1), choice), mean(pick(read - plain), choice), mean(of_open(heard - plain), ring),
            mean(of_open(heard - plain), ring & is_open[:, 0])]


def hear(song):
    import soundfile as sf
    import torch
    from leadsheet.guitar import overtones
    torch.set_num_threads(1)
    where, caught = "cuda" if torch.cuda.is_available() else "cpu", {}

    def find(notes, low=None, path=None, *_):
        engines = sys._getframe(1).f_locals
        caught.update({k: engines[k] for k in ("notes", "fnet", "alone", "guitar", "options")})
        caught["likely"] = np.log(tuningfinder.chances(tuningfinder.table(notes), low, tuningfinder.load(path)) + 1e-12)
        raise Enough
    usual, tuningfinder.find = tuningfinder.find, find
    try:
        run.analyze(song.id, {**{k: str(m) for k, m in run.models(song).items()}, "tuning_ear": "off"})
    except Enough:
        pass
    finally:
        tuningfinder.find = usual
    main = tabs.main_guitar(tabs.read(catalog.tab_of(song.id)))
    truth, guitars = Guitar(score.opens(main), main.capo), [g for _, _, g in tuningfinder.GUITARS]
    ways = {}
    for k in np.argsort(-caught["likely"]):
        ways.setdefault(tuple(guitars[k].open), (guitars[k], caught["likely"][k]))
        if len(ways) == BEST:
            break
    known = {tuple(g.open): p for g, p in zip(guitars, caught["likely"])}
    ways.setdefault(tuple(truth.open), (truth, known.get(tuple(truth.open), np.nan)))
    notes, trained = caught["notes"], stringnet.load(str(run.models(song)["string_model"]))
    for net in trained[3]:
        net.to(where)
    sound, rate = sf.read(caught["alone"] or caught["guitar"], dtype="float32", always_2d=True)
    assert rate == overtones.RATE
    notes = sorted(notes, key=lambda n: (n["start"], n["pitch"]))
    start, end, pitch = (np.array([n[k] for n in notes]) for k in ("start", "end", "pitch"))
    inputs = {**stringnet.pictures(sound.mean(1), start, end, pitch), "pitch": pitch, "start": start, "conf": np.array([n.get("conf", 1.) for n in notes])}
    out = [(o, p, o == tuple(truth.open), judged(notes, inputs, g, caught["options"], caught["fnet"]["frets"], trained, where)) for o, (g, p) in ways.items()]
    OUT.mkdir(exist_ok=True)
    (OUT / f"{song.id}.pkl").write_bytes(pickle.dumps((song.artist, tuple(truth.open), len(notes), out)))


def _hear(song):
    try:
        hear(song)
        return f"{song.id} done"
    except Exception as e:
        import traceback
        return f"!! {song.id}: {e!r} {traceback.format_exc()[-300:]}"


def kind(opens):
    """Which of today's kinds of tuning it is."""
    steps = np.subtract(opens, STANDARD)
    for name, usual in tuningfinder.KINDS.items():
        if len(by := set(steps - usual)) == 1:
            by = by.pop()
            return ("standard" if by == 0 else "capo" if by > 0 else "lower") if name == "standard" else "drop" if "drop" in name else "open"
    return "unusual"


def weights(songs, use, pull=0.02, rounds=400):
    """How much the finder's logarithm and each of `use` count, so that the right tuning wins among those looked at."""
    import torch
    w = torch.zeros(1 + len(use), requires_grad=True)
    with torch.no_grad():
        w[0] = 1
    best = torch.optim.Adam([w], 0.05)
    some = [(x[:, [0, *(1 + u for u in use)]], right) for x, right in songs if right.any()]
    signs, there = np.zeros((len(some), BEST + 1, 1 + len(use)), np.float32), np.zeros((len(some), BEST + 1), bool)
    for i, (x, _) in enumerate(some):
        signs[i, :len(x)], there[i, :len(x)] = x, True
    signs, there, truth = torch.from_numpy(signs), torch.from_numpy(there), torch.tensor([int(np.flatnonzero(right)[0]) for _, right in some])
    for _ in range(rounds):
        loss = torch.nn.functional.cross_entropy((signs @ w).masked_fill(~there, -1e4), truth) + pull * (w[1:] ** 2).sum()
        best.zero_grad()
        loss.backward()
        best.step()
    return w.detach().numpy()


def tell():
    from models.stringnet import data
    songs = []
    for f in sorted(OUT.glob("*.pkl")):
        artist, truth, many, ways = pickle.loads(f.read_bytes())
        ways = [w for w in ways if w[3] is not None and np.isfinite(w[3]).all()]
        x = np.array([[w[1], *w[3]] for w in ways], float)
        songs.append(dict(id=f.stem, fold=data.fold(artist), kind=kind(truth), x=x, right=np.array([w[2] for w in ways]), listed=np.isfinite(x[:, 0])))
    spread = np.array([s["x"][s["listed"], 1:].std(0) for s in songs]).mean(0) + 1e-9
    for s in songs:
        s["x"][:, 1:] = (s["x"][:, 1:] - s["x"][s["listed"], 1:].mean(0)) / spread
        s["x"], s["right"], s["free"] = s["x"][s["listed"]], s["right"][s["listed"]], (s["x"], s["right"])  # `free`: with an unusual tuning
    print(len(songs), "songs; the right tuning is among those looked at in", sum(s["right"].any() for s in songs))
    names = ("standard", "lower", "drop", "open", "capo", "unusual")

    def line(name, won):
        print(f"{name:42s}{sum(won):4d}   " + "  ".join(f"{k} {sum(w for w, s in zip(won, songs) if s['kind'] == k)}/{sum(s['kind'] == k for s in songs)}" for k in names))
    line("the finder of today", [s["right"][s["x"][:, 0].argmax()] for s in songs])
    print("each sign by itself: songs right, and how often it puts the right one above another")
    for i, name in enumerate(SIGNS, 1):
        above = [np.mean([s["x"][s["right"], i] > v for v in s["x"][~s["right"], i]]) for s in songs if s["right"].any()]
        top = [np.mean(s["x"][s["right"], i] > s["x"][s["x"][:, 0].argmax(), i]) for s in songs if s["right"].any() and not s["right"][s["x"][:, 0].argmax()]]
        line(f"  {name} ({100 * np.mean(above):.0f}%, {100 * np.mean(top):.0f}% where it errs)", [s["right"][s["x"][:, i].argmax()] for s in songs])
    print("with the finder, weighed on the other artists")
    for name, use in (("finder's own answer, weighed again", []), *((n, [i]) for i, n in enumerate(SIGNS)), ("the listeners' signs", [2, 3, 4, 5, 9, 10]),
                      ("the reader's signs", [6, 7, 8]), ("all that listens", [2, 3, 4, 5, 6, 7, 8, 9, 10]), ("everything", list(range(len(SIGNS))))):
        won = [None] * len(songs)
        for k in range(data.FOLDS):
            w = weights([(s["x"], s["right"]) for s in songs if s["fold"] != k], use)
            for j, s in enumerate(songs):
                if s["fold"] == k:
                    won[j] = bool(s["right"][(s["x"][:, [0, *(1 + u for u in use)]] @ w).argmax()])
        line("  " + name, won)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("hear", "tell"))
    ask.add_argument("songs", nargs="?")
    ask.add_argument("--jobs", type=int, default=24)
    a = ask.parse_args()
    if a.what == "hear":
        wanted = set(Path(a.songs).read_text().split())
        songs = [s for s in catalog.train_songs() if s.id in wanted and not (OUT / f"{s.id}.pkl").exists()]
        spawn = get_context("spawn")
        with spawn.Pool(a.jobs, run._start, (spawn.Semaphore(3),)) as pool:
            for line in pool.imap_unordered(_hear, songs):
                print(line, flush=True)
        return
    tell()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
