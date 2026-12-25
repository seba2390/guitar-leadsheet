"""Train the app's voicing model (leadsheet/guitar/voicing.py): which pitches the main guitar holds in each chord.

    python -m models.voicing.train            five-fold check, by artist: how much of the shapes is right?
    python -m models.voicing.train --save     train on all of the songs and write leadsheet/data/voicing.pt

Run it after benchmark.run has heard the songs and models.fingering has made its five models;
validation and test songs are never opened.
"""
import argparse
import multiprocessing

import numpy as np

from benchmark import catalog, tabs
from leadsheet.guitar import voicing
from leadsheet.guitar.tuning import Guitar
from ..common.folds import FOLDS, fold, held_artist

EPOCHS, BATCH, LONGEST = 12, 2048, 8.0


def unseen(artist, data=catalog.DATA):
    """The model of the five-fold check that was not trained on this artist."""
    return data / f"voicing-fold{fold(artist)}.pt"


def look(song, options=(), held_artist_name=None):
    """(the artist's fold, clues, which pitches are held, how much each counts), or None if the song says
    nothing. A chord of ours is held against the tab's chord it covers most; every song counts the same."""
    import torch
    from benchmark import run, score
    torch.set_num_threads(1)
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return None
    artist = held_artist_name or song.artist
    others = {k: str(v) for k, v in run.unseen(artist).items() if k != "shape_model"}
    main = tabs.main_guitar(tab)
    if main is None or len(main.tuning) != 6:
        return None
    got = run.analyze(song.id, {"clues": "1", "second": "off", **others, "string_model": "off", "tuning_ear": "off",
                                **run.known(tab), **run.by_fold(dict(options), artist)})
    x, ask = got.get("clues", (None, None))
    if x is None:
        return None
    segs, best, by = got["segments"], {}, Guitar(score.opens(main), main.capo).by  # pitches as if standard
    for a, b, shape in score.held(tab):
        a, b = max(float(fit(a)), 0.0), float(fit(b))
        both = [min(b, s["end"]) - max(a, s["start"]) for s in segs]
        i = int(np.argmax(both))
        if both[i] > 0 and b - a > best.get(i, (0,))[0]:
            best[i] = b - a, [midi - by - voicing.LOW for _, midi in shape.values() if voicing.LOW <= midi - by < voicing.HIGH]
    if not best:
        return None
    held, weight = np.zeros(ask.shape, bool), np.zeros(ask.shape)
    for i, (long, pitches) in best.items():
        held[i, pitches], weight[i] = True, min(long, LONGEST)
    use = (ask | held) & (weight > 0)
    return fold(song.artist), x[use], held[use], weight[use] / weight[:, 0].sum()


def train(found, epochs=EPOCHS, seed=0):
    import torch
    torch.manual_seed(seed)
    x, y, w = (torch.from_numpy(np.concatenate([f[k] for f in found]).astype(np.float32)) for k in (1, 2, 3))
    w = w / w.mean()
    net = voicing.build(x.shape[1])
    best = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.03)
    pace = torch.optim.lr_scheduler.OneCycleLR(best, 4e-3, total_steps=epochs * (len(x) // BATCH + 1))
    for _ in range(epochs):
        for at in torch.randperm(len(x)).split(BATCH):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[at])[:, 0], y[at], w[at])
            best.zero_grad()
            loss.backward()
            best.step()
            pace.step()
    return net.eval()


def main():
    import torch

    from benchmark import run
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--opt", action="append", default=[], help="engine option key=value, as for benchmark.run")
    args = ap.parse_args()
    options = dict(o.split("=", 1) for o in args.opt)
    songs = [s for s in catalog.train_songs() if (run.RUNS / s.id / "timing.npz").exists()]
    spawn = multiprocessing.get_context("spawn")
    write = lambda file, net: torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, file)
    losses = []
    with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(3),)) as pool:
        for k in [None] if args.save else range(FOLDS):
            artist = held_artist(songs, k)
            rows = pool.starmap(look, [(s, options, artist) for s in songs], chunksize=1)
            found = [f for f in rows if f]
            print(f"fold {k}: {len(found)} songs, {sum(len(f[1]) for f in found)} pitches in chords", flush=True)
            net = train([f for f in found if f[0] != k])
            if args.save:
                write(voicing.WEIGHTS, net)
                catalog.keep_learned("shape_model", [s for s, row in zip(songs, rows) if row])
                return print("wrote", voicing.WEIGHTS)
            write(catalog.DATA / f"voicing-fold{k}.pt", net)
            for _, x, held, w in (f for f in found if f[0] == k):
                with torch.no_grad():
                    p = torch.sigmoid(net(torch.from_numpy(x))[:, 0]).numpy()
                losses.append(((p > 0.5) == held) @ w / w.sum())
    print(f"held or not, artists not learned from: {100 * np.mean(losses):.1f}% of the pitches right")


if __name__ == "__main__":
    main()
