"""Stop the real, held-artist engine at tuning. Save train observations only."""
import argparse
import sys
import time
from contextlib import nullcontext
from unittest.mock import patch

import numpy as np
import torch

from benchmark import catalog, run, score, tabs
from experiments.clean import paired
from leadsheet.guitar import tuningnet as tn, tuningfinder as tf
from models.common.folds import fold

ROOT = catalog.DATA / "neck"


class Done(Exception):
    pass


def capture(song):
    if song.split != "train":
        raise ValueError("Train only")
    d = {}
    judge, judged, find, says, hears = tn.judge, tn.judged, tn.find, tn.Ear.says, tn.LowNet.hears

    def stop(*args):
        d["extra"] = tf.table(sys._getframe(1).f_locals["faint"])
        find(*args)
        raise Done

    def ear(*args):
        z = says(*args)
        d["ear"] = z.numpy()
        return z

    def lowest(*args):
        h = hears(*args)
        d["low"] = tn.low_notes(h)
        d["frames"] = h
        return h

    def vote(*args):
        z = judged(*args)
        d.update(parts=z, shortlist=args[-1])
        return z

    def record(rows, signs, clips, x, faster, base, trained, where):
        full = judge(rows, signs, clips, x, faster, base, trained, where)
        listeners, counts = trained
        assert len(listeners) == 1
        h = d.pop("frames")
        before = tn.finder(base) + tn.USUAL * counts["usual"] + tn.chroma(x) @ counts["chroma"]
        first = before + d["low"] @ counts["low"]
        k = np.argsort(-first)[:tn.SHORTLIST]
        np.testing.assert_array_equal(tn.WAYS[k], d.pop("shortlist"))
        np.testing.assert_allclose(full[k], first[k] + counts["judge"] * d["parts"].mean(0))
        d.update(rows=rows, signs=signs, finder=tn.finder(base), full=full, first=first, before=before,
                 whose=tn.whose(h, rows, faster), chroma=tn.chroma(x), faster=faster)
        return full

    models = run.models(song)
    with patch.object(tn, "find", stop), patch.object(tn, "judge", record), patch.object(tn, "judged", vote), \
         patch.object(tn.Ear, "says", ear), patch.object(tn.LowNet, "hears", lowest):
        try:
            run.analyze(song.id, {**{k: str(v) for k, v in models.items()}, "cache_pictures": "1"})
        except Done:
            pass
    return d


def reference(song, d):
    tab, fit, tight = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    when = run.heard_when(song.id, fit)
    ref = np.array([(n.start, n.end, n.midi, n.string, n.fret) for n in main.notes])
    ref[:, :2] = when(ref[:, :2].ravel()).reshape(-1, 2)
    for name in ("rows", "extra"):
        notes = [dict(start=r[0], pitch=r[2], index=i) for i, r in enumerate(d[name])]
        labels = np.full((len(notes), 2), -1)
        for n, got in score.match(when, main.notes, notes):
            labels[got["index"]] = n.string, n.fret
        d[name + "_labels"] = labels
    d.update(ref=ref, truth=np.array(score.opens(main)), capo=main.capo, aligned=tight >= score.TIGHT,
             fold=fold(song.artist), sid=song.id)
    return d


def data():
    out = []
    for song in catalog.train_songs():
        with np.load(ROOT / f"{song.id}.npz") as f:
            if f["fold"] != fold(song.artist) or f["sid"] != song.id:
                raise ValueError(song.id)
            out.append(reference(song, dict(f)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    run._start(nullcontext())
    songs = {s.id: s for s in catalog.load() if s.split in ("train", "validation")}
    checks = {name: paired.read(tag, songs) for name, tag in (("full", "expanded92"), ("finder", "finder92"))}
    for i, s in enumerate(sorted(catalog.train_songs(), key=lambda s: fold(s.artist))[:a.limit]):
        path = ROOT / f"{s.id}.npz"
        if path.exists():
            continue
        t = time.monotonic()
        d = capture(s)
        truth = score.opens(tabs.main_guitar(catalog.read_tab(s.id)))
        for key, check in checks.items():
            assert (tuple(tn.WAYS[d[key].argmax()]) == truth) == check[s.id]["tuning"]
        with path.with_suffix(".tmp").open("wb") as file:
            np.savez(file, **d, fold=fold(s.artist), sid=s.id)
        path.with_suffix(".tmp").replace(path)
        print(i, round(time.monotonic() - t, 3), path.stat().st_size, torch.cuda.max_memory_allocated() // 2**20, flush=True)
