"""Fast selection-only screen before the expensive string and diagram passes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from time import perf_counter
from unittest.mock import patch

import numpy as np
from benchmark import catalog, recordings, run, score, tabs
from experiments.attacks.replay import panel, window, others
from leadsheet import engine
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import pitch
from .decode import rerank
from .replay import ROOT


def capture(song):
    if song.split != "train" or not recordings.audio_of(song.id):
        raise ValueError("Expected admitted train song")
    folder = run.folder(song.id)
    options = {k: str(v) for k, v in run.models(song).items()}
    options.update(cents=int((folder / "cents.txt").read_text()), cache_pictures="1")
    choose = chooser.choose
    raw = []

    def all_notes(*args):
        raw.extend(choose(*args[:-1], -1.))
        return [n for n in raw if n["conf"] > args[-1]]

    with patch.object(chooser, "choose", all_notes):
        res = engine.analyze_audio(folder / "mix.wav", folder / "stems/htdemucs/mix/no_vocals.wav",
                                   folder, song.id, options, progress=lambda *_: None)
    view = score.view(res)
    tab, fit, tight = run.lined_up(song.id)
    old = json.loads((run.RESULTS / "drone019.json").read_text())["songs"][song.id]
    got = score.score(song, tab, fit, tight, view)
    if got != old["scores"]:
        delta = {k: v - old["scores"][k] for k, v in got.items() if old["scores"][k] != v}
        print("control delta", song.id, delta, flush=True)
        if got.keys() != old["scores"].keys() or any(abs(v) > 1e-10 for v in delta.values()):
            raise ValueError("Control drift")
    with (ROOT / "first" / (song.id + ".json")).open("x") as f:
        json.dump(dict(raw=raw, notes=view["notes"], strings=view["open"], shapes=view["shapes"]),
                  f, default=lambda x: x.item())


def screen(job):
    song, modes = job
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    raw = json.loads((ROOT / "first" / (song.id + ".json")).read_text())["raw"]
    main = tabs.main_guitar(tab).notes
    result = []
    for mode in modes:
        pool = raw if mode == "base" else rerank(song, mode, raw)[0]
        est = window(tab, fit, [dict(n, start=n["start"] / speed) for n in pool if n["conf"] > chooser.KEEP])
        own = len(score.match(fit, main, est))
        p, r = len(score.match(fit, others(tab), est)) / len(est), own / len(main)
        result.append([p, r, 2*p*r/(p+r), own/len(est), 2*own/(len(est)+len(main))])
    return np.array(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    modes = ["base", *args.modes]
    songs = catalog.train_songs() if args.all else panel()
    start = perf_counter()
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as workers:
        if args.capture:
            (ROOT / "first").mkdir()
            list(workers.map(capture, songs))
        else:
            rows = [r for r in workers.map(screen, [(s, modes) for s in songs]) if r is not None]
            print(len(rows), "Notes P R F main P F, before placement")
            for mode, result in zip(modes, np.mean(rows, 0)):
                print(mode, np.round(100 * result, 3))
    print("seconds", perf_counter() - start)
