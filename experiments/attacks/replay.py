"""Train-only end-to-end comparisons. All clocks outside the chooser are recording seconds."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import multiprocessing as mp
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmark import catalog, recordings, run, score, tabs
from benchmark.admission.isolated import who
from leadsheet import engine
from leadsheet.guitar import tab as hand
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import pitch

PANEL = Path(__file__).with_name("panel.txt")
ROOT = catalog.DATA / "attacks"


def panel():
    songs = {s.id: s for s in catalog.train_songs()}
    return [songs[sid] for sid in PANEL.read_text().splitlines()]


def window(tab, fit, notes):
    a, b = fit(0.) - .1, fit(tab.duration)
    return [n for n in notes if a <= n["start"] <= b]


def exact(ref, est, fit):
    pairs = score.match(fit, ref, est)
    right = sum((n.string, n.fret) == (e.get("string"), e.get("fret")) for n, e in pairs)
    return dict(tab_r=right / len(ref), tab_p=right / max(1, len(est)), tab_f=2 * right / (len(ref) + len(est)))


def others(tab):
    return [n for track in tab.tracks if any(track.tuning) and not re.search(score.VOICE, track.name, re.I)
            for n in track.notes]


def budget(tab, fit, raw, est):
    ref = tabs.main_guitar(tab).notes
    kept = [n for n in raw if n["conf"] > chooser.KEEP]
    out = {}
    for key, notes in (("raw", raw), ("hint", [n for n in raw if n["conf"] > chooser.HINT]), ("kept", kept), ("final", est)):
        own = score.match(fit, ref, notes)
        main = {id(e) for _, e in own}
        any_player = {id(e) for _, e in score.match(fit, others(tab), notes)}
        out.update({key: len(main) / len(ref), key + "_density": len(notes) / len(ref),
                    key + "_other": len(any_player - main) / max(1, len(notes)),
                    key + "_main_only": len(main - any_player) / max(1, len(notes)),
                    key + "_neither": 1 - len(main | any_player) / max(1, len(notes))})
    out["late50"] = sum(abs(fit(n.start) - e["start"]) > .05 for n, e in own) / max(1, len(own))
    out["quiet"] = sum(e["amp"] < .2 for _, e in own) / len(ref)
    # Overlapping signatures, not ground truth about which instrument made the sound.
    near = chooser._nearest(raw)
    start, midi = fit(np.array([n.start for n in ref])), np.array([n.midi for n in ref])
    dist = near(start, midi)
    out["miss_near"] = np.mean((dist > .1) & (dist <= .2))
    out["miss_far"] = np.mean(dist > .2)
    repeats = {id(n) for n, e in own}
    order = np.lexsort((start, midi))
    rapid = order[1:][(np.diff(midi[order]) == 0) & (np.diff(start[order]) <= .25)]
    if len(rapid):
        out["rapid_r"] = sum(id(ref[i]) in repeats for i in rapid) / len(rapid)
    extra = [e for e in est if id(e) not in main | any_player]
    if extra:
        at, p = (np.array([e[k] for e in extra]) for k in ("start", "pitch"))
        attack = chooser._nearest([dict(start=t, pitch=m) for t, m in zip(start, midi)])
        release = chooser._nearest([dict(start=fit(n.end), pitch=n.midi) for n in ref])
        out["duplicate"] = np.mean(attack(at, p) <= .1)
        out["octave"] = np.mean(np.minimum(attack(at, p - 12), attack(at, p + 12)) <= .1)
        out["harmonic"] = np.mean(attack(at, p - 19) <= .1)
        out["tail"] = np.mean((release(at, p) <= .1) & (attack(at, p) > .1))
    return out


def oracle(kind, raw, tab, fit, scale):
    notes = [dict(n, start=n["start"] / scale) for n in raw]
    pool = window(tab, fit, notes)
    if kind == "clean":
        pool = [n for n in pool if n["conf"] > chooser.KEEP]
    selected = {id(e) for _, e in score.match(fit, tabs.main_guitar(tab).notes, pool)}
    return [dict(n, conf=1. if kind == "perfect" else max(n["conf"], chooser.KEEP + .001))
            for n, e in zip(raw, notes) if id(e) in selected]


def measure(job, *, current=False):
    song, modes = job
    if song.split != "train" or recordings.links()[song.id]["confidence"] != "confirmed":
        raise ValueError("Expected a confirmed train recording")
    import torch
    start = perf_counter()
    folder = run.folder(song.id)
    tab, fit, tight = run.lined_up(song.id)
    opts = {k: str(v) for k, v in run.models(song).items()}
    if len(opts) != 8 or not all(Path(v).is_file() for v in opts.values()):
        raise FileNotFoundError("Missing artist fold")
    mix, stems = folder / "mix.wav", folder / "stems/htdemucs/mix"
    if not recordings.audio_of(song.id) or not all(p.exists() for p in (mix, stems / "alone.wav", stems / "no_vocals.wav")):
        raise FileNotFoundError("Expected checked inputs")
    cents = int((folder / "cents.txt").read_text())
    scale = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    io = perf_counter() - start
    choose, place = chooser.choose, hand.place
    control = "drone019" if current else "reach92"
    baseline = json.loads((run.RESULTS / f"{control}.json").read_text())["songs"][song.id]
    rows = {}
    for mode in modes:
        if tight < score.TIGHT and mode in ("perfect", "recover", "clean"):
            continue
        captured, placements, times = [], [], {"io": io}
        order = []
        prediction = None

        def select(net, band, second, beats, places, alone, path, keep):
            nonlocal prediction
            if not alone or second:
                raise ValueError("Expected both isolated views and no optional listener")
            t = perf_counter()
            args = net, band, second, beats, places, alone, path
            raw = choose(*args, -1.)
            captured.extend(raw)
            if mode in ("perfect", "recover", "clean"):
                raw = oracle(mode, raw, tab, fit, scale)
            elif current and mode != "base":
                from experiments.attribution.decode import rerank
                raw, prediction = rerank(song, mode, raw)
            elif mode.startswith(("field", "rank", "neck")):
                from .field import predict, propose
                prediction = predict(mode, song, net, band, alone)
                if not mode.startswith("neck"):
                    raw = propose(prediction, raw, alone, mode.startswith("field"))
            elif mode not in ("base", "off", "diagrams", "sum", "blend", "occupied", "open"):
                from .probes import change
                raw = change(mode, song, raw, args, choose)
            times["choose"] = perf_counter() - t
            return [n for n in raw if n["conf"] > keep]

        def position(notes, costs, strings):
            order.append("place")
            if current and placements and prediction is not None:
                from experiments.attribution.decode import adjust
                costs = adjust(notes, costs, prediction)
            if mode == "occupied" and not placements:
                from .probes import occupied
                costs = occupied(notes, costs, strings)
            if mode in ("open", "both", "balance"):
                from .register import adjust
                costs = adjust(notes, costs, strings, "open")
            if mode.startswith("neck"):
                from .field import frets
                sounding = [n for n in captured if n["conf"] > chooser.KEEP]
                if any(a["start"] != b["start"] for a, b in zip(sounding, notes, strict=True)):
                    raise ValueError("Note order changed before placement")
                costs = frets(prediction, sounding, costs)
            placements.append(place(notes, costs, strings))
            return placements[0] if mode == "diagrams" else placements[-1]

        out, wide = folder, stems / "no_vocals.wav"
        if mode in ("sum", "blend", "split", "rivals") or mode.startswith("sum-"):
            from .stems import inputs
            out, wide = inputs(song, "blend" if mode == "blend" else "sum")
        unchanged = mode == "base" or current and (mode.endswith("+place") or mode in ("habit", "timbre"))
        options = dict(opts, cents=cents, cache_pictures="1" if unchanged else "0")
        if not current:
            options["hand_position"] = "off"
        if mode == "off":
            options["string_model"] = "off"
        t = perf_counter()
        follow = hand.follow if current else None

        def track(*args):
            order.append("follow")
            return follow(*args)

        tracking = patch.object(hand, "follow", track) if current else nullcontext()
        with patch.object(chooser, "choose", select), patch.object(hand, "place", position), tracking:
            result = engine.analyze_audio(mix, wide, out, song.id, options, progress=lambda *_: None)
        elapsed = perf_counter() - t
        if current and order != ["place", "follow", "place"]:
            raise RuntimeError("Expected diagrams, hand tracking, then final TAB")
        if not captured or len(placements) != (1 if mode == "off" else 2):
            raise RuntimeError("Missing chooser or placement pass")
        view = score.view(result)
        t = perf_counter()
        scores = score.score(song, tab, fit, tight, view)
        if mode == "base":
            old = baseline["scores"]
            if scores.keys() != old.keys() or tight != baseline["tight"]:
                raise ValueError("Control eligibility or alignment changed")
            times["max_diff"] = max(abs(scores[k] - old[k]) for k in scores)
            if times["max_diff"] > 1e-7:
                print("control delta", song.id, {k: scores[k] - old[k] for k in scores if scores[k] != old[k]}, flush=True)
            if times["max_diff"] > 1e-5:
                raise ValueError("Control drift; investigate before comparing")
        times["score"] = perf_counter() - t
        if tight >= score.TIGHT:
            est = window(tab, fit, view["notes"])
            t = perf_counter()
            scores.update(exact(tabs.main_guitar(tab).notes, est, fit))
            if current:
                from experiments.attribution.replay import details
                scores.update(details(tabs.main_guitar(tab).notes, est, fit))
            times["match"] = perf_counter() - t
            if mode == "base":
                raw = window(tab, fit, [dict(n, start=n["start"] / scale) for n in captured])
                scores.update(budget(tab, fit, raw, est))
        net = result["meta"]["timings"]["networks"]
        rows[mode] = {"scores": scores, "time": dict(times, engine=elapsed, features=net,
                      decode=elapsed - net - times["choose"], gpu=torch.cuda.max_memory_allocated() / 2**20)}
    return song.id, rows


def report(rows, songs, modes):
    for mode in modes:
        subset = [r[mode] for r in rows.values() if mode in r]
        for group in ("time", "scores"):
            keys = sorted(set().union(*(r[group] for r in subset)))
            means = {k: np.mean([r[group][k] for r in subset if k in r[group]]) for k in keys}
            scale = 100 if group == "scores" else 1
            print(mode, group, " ".join(f"{k}={v * scale:.3f}" for k, v in means.items()))
        if mode == "base":
            print("maximum control deviation", max(r["time"]["max_diff"] for r in subset))
            continue
        for metric in ("notes_f", "tab_r", "tab_f", "shape"):
            changes = defaultdict(list)
            for s in songs:
                r = rows[s.id]
                if metric in r["base"]["scores"] and mode in r:
                    changes[who(s.artist)].append(100 * (r[mode]["scores"][metric] - r["base"]["scores"][metric]))
            if changes:
                delta = np.array([np.mean(v) for v in changes.values()])
                print(metric, "artists/wins", len(delta), sum(delta > 1e-6), "min/median/max/SD",
                      np.round([delta.min(), np.median(delta), delta.max(), delta.std()], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("modes", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--jobs", type=int, default=3)
    a = parser.parse_args()
    songs = catalog.train_songs() if a.all else panel()
    modes = ["base", *a.modes]
    ROOT.mkdir(exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        rows = dict(pool.map(measure, [(s, modes) for s in songs]))
    with (ROOT / f"{a.tag}.json").open("x") as f:
        json.dump(rows, f)
    print("wall", round(perf_counter() - start, 2))
    report(rows, songs, modes)
