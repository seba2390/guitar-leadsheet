"""Locate tuning errors in the expanded fit. No fitting or changes to the app."""
from multiprocessing import get_context
from unittest.mock import patch

import numpy as np
import torch

from benchmark import catalog, run, score, tabs
from experiments.clean import paired
from leadsheet.guitar import tuningnet as tn
from models.tuningnet import train, vote


def trace(song):
    """Remove only the judge's final vote, keeping the same shortlist and other clues."""
    torch.set_num_threads(1)
    judge, judged, low_notes = tn.judge, tn.judged, tn.low_notes
    votes, lows, evidence = [], [], {}

    def record_low(heard):
        values = low_notes(heard)
        lows.append(values)
        return values

    def record(net, time, pitch, note, ear, ways):
        values = judged(net, time, pitch, note, ear, ways)
        votes.append((ways, values.mean(0)))
        return values

    def capture(rows, low, heard, x, faster, base, trained, where):
        votes.clear()
        lows.clear()
        full = judge(rows, low, heard, x, faster, base, trained, where)
        listeners, counts = trained
        if len(votes) != len(listeners) or len(lows) != len(listeners):
            raise ValueError("Incomplete tuning votes")
        finder = tn.finder(base)
        prior = counts["usual"] * tn.USUAL
        chroma = tn.chroma(x) @ counts["chroma"]
        bass = np.mean(lows, 0) @ counts["low"]
        before = finder + prior + chroma + bass
        some = np.argsort(-before)[:tn.SHORTLIST]
        for ways, _ in votes:
            np.testing.assert_array_equal(ways, tn.WAYS[some])
        expected = before[some] + np.mean([v for _, v in votes], 0) * counts["judge"]
        np.testing.assert_allclose(full[some], expected)
        evidence.update(finder=finder, no_chroma=finder + prior + bass, no_low=finder + prior + chroma,
                        before=before, full=full)
        return full

    with patch.object(tn, "judge", capture), patch.object(tn, "judged", record), patch.object(tn, "low_notes", record_low):
        _, result, error = run.one((song, {"cache_pictures": "1"}))
    if error:
        raise RuntimeError(error)
    truth = score.opens(tabs.main_guitar(catalog.read_tab(song.id)))
    correct = (tn.WAYS == truth).all(1)
    if correct[evidence["full"].argmax()] != result["scores"]["tuning"]:
        raise ValueError("The recorded decision differs from the engine")
    return correct, evidence


def decisions():
    songs = {s.id: s for s in catalog.load() if s.split in ("train", "validation")}
    auto, finder = [paired.read(tag, songs) for tag in ("expanded92", "finder92")]
    spawn = get_context("spawn")
    with spawn.Pool(3, run._start, (spawn.Semaphore(1),)) as pool:
        rows = pool.map(trace, songs.values(), chunksize=1)
    correct = np.stack([c for c, _ in rows])
    seen = np.arange(len(rows))
    scores = {k: np.stack([d[k] for _, d in rows]) for k in rows[0][1]}
    picked = {k: x.argmax(1) for k, x in scores.items()}
    hits = {k: correct[seen, v] for k, v in picked.items()}
    for name, reference in (("full", auto), ("finder", finder)):
        np.testing.assert_array_equal(hits[name], [reference[i]["tuning"] for i in songs])
    on_list = correct.any(1)
    on_shortlist = (correct & np.isfinite(scores["full"])).any(1)
    standard = (tn.WAYS == tn.STANDARD).all(1)
    for split in ("train", "validation"):
        group = np.array([s.split == split for s in songs.values()])
        print(split, group.sum(), "listed", on_list[group].sum(), "shortlisted", on_shortlist[group].sum())
        for name, hit in hits.items():
            print(name, "right", hit[group].sum(), "chose standard", standard[picked[name][group]].sum())
        for a, b in (("finder", "before"), ("no_chroma", "before"), ("no_low", "before"), ("before", "full")):
            print(a, "->", b, "changed", ((picked[a] != picked[b]) & group).sum(),
                  "fixed", (group & ~hits[a] & hits[b]).sum(), "broke", (group & hits[a] & ~hits[b]).sum())
        if split == "train":
            kinds = np.array([train.kind(tn.WAYS[c.argmax()]) if c.any() else "unlisted" for c in correct])
            for kind in np.unique(kinds[group]):
                mask = group & (kinds == kind)
                print(kind, mask.sum(), "correct", hits["full"][mask].sum(),
                      "called standard", standard[picked["full"][mask]].sum())
            ranked = np.argsort(-scores["full"], 1)
            right = correct & np.isfinite(scores["full"])
            print("top 1/2/3/5/10", [np.take_along_axis(right[group], ranked[group, :k], 1).sum()
                                     for k in (1, 2, 3, 5, 10)])


def generalization():
    """Give each judge the same out-of-fold input per train recording, even on its own artists."""
    songs = vote.songs()
    listeners, counts = tn.load()
    print("app judge coefficient", float(counts["judge"]))
    for d in songs:
        _, _, usual, _ = listeners[d["fold"]]
        heard = vote.heard("blindlong", d, "cuda")
        d["ear"] = tn.beyond(np.log(np.maximum(heard, 1e-6)), usual)
    np.testing.assert_array_equal(train.OPENS, tn.WAYS)
    listed = np.array([(tn.WAYS == d["opens"]).all(1).any() for d in songs])
    for k, (_, _, _, net) in enumerate(listeners):
        net.cuda()
        same = np.array([d["fold"] == k for d in songs])
        correct = np.array([(tn.WAYS[train.judged(net, d).mean(0).argmax()] == d["opens"]).all() for d in songs])
        print("fold", k, "seen", correct[listed & ~same].sum(), "/", listed[~same].sum(),
              "held", correct[listed & same].sum(), "/", listed[same].sum())


if __name__ == "__main__":
    generalization()
    decisions()
