"""How far up the neck does the part live? Screen final placement with fixed notes and reader."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score, tabs
from benchmark.admission.isolated import who
from leadsheet.guitar import tab as hand
from leadsheet.notes import notechooser
from leadsheet.sound import features, pitch
from .replay import exact, window
from .stems import clock


def positions(ref, fit, before, after):
    """Matched notes only. Require support on both sides of the comparison."""
    pairs = [score.match(fit, ref, notes) for notes in (before, after)]
    rows = [np.array([(n.midi, n.fret, e["fret"]) for n, e in notes]).reshape(-1, 3) for notes in pairs]
    out = defaultdict(list)
    for x in rows:
        for label, mask in (("low", x[:, 1] < 9), ("high", x[:, 1] >= 9)):
            if mask.sum() >= 20:
                out[label].append(np.mean(x[mask, 1] == x[mask, 2]))
        for p in np.unique(x[:, 0]):
            for lo, hi in ((1, 6), (7, 19)):
                mask = (x[:, 0] == p) & (x[:, 1] >= lo) & (x[:, 1] <= hi)
                if mask.sum() >= 5:
                    out[int(p)].append(np.mean(x[mask, 1] == x[mask, 2]))
    return {k: v for k, v in out.items() if len(v) == (2 if isinstance(k, str) else 4)}


def adjust(notes, costs, strings, mode):
    p = np.array([n["pitch"] for n in notes])
    conf = np.array([n["conf"] for n in notes])
    strong = p[(conf > .6) & (p >= min(strings)) & (p <= max(strings) + hand.MAX_FRET)]
    if len(strong) < 20:
        return costs
    fret = p[:, None] - strings
    # When the low strings are silent, compare the register with the lowest
    # string rather than assuming the player is using the first position.
    low = np.percentile(strong, 10) - min(strings)
    center = np.clip(low, 0, 12)
    if mode == "local":
        from scipy.ndimage import percentile_filter
        center = (percentile_filter(p, 10, size=101) - min(strings)).clip(0, 12)[:, None]
    if mode == "open":
        return costs - 1.5 * (fret == 0) * np.mean(np.isin(strong, strings))
    distance = np.minimum(np.abs(fret - center), 10)
    strength = {"mild": .18, "strong": .5, "local": .35, "high": .5}[mode]
    if mode == "high":
        strength *= np.clip((low - 4) / 6, 0, 1)
    return costs + strength * distance


def screen(song):
    tab, fit, tight = run.lined_up(song.id)
    if tight < score.TIGHT:
        return None
    run._start(mp.Semaphore(1))
    original = hand.place
    stages = []

    def capture(*args):
        stages.append(args)
        return original(*args)

    with patch.object(hand, "place", capture):
        v = score.view(run.analyze(song.id, dict(cache_pictures="1", hand_position="off",
                                                **{k: str(x) for k, x in run.models(song).items()})))
    notes, costs, strings = stages[0]
    ref = tabs.main_guitar(tab).notes
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    by = v["open"][0] - strings[0]
    sub = clock(run.folder(song.id), cents)
    alone = features.by_itself(sub / "alone.wav", sub)
    attacks = notechooser.attacks([dict(n, pitch=n["pitch"] + by) for n in notes], alone)
    segments = [dict(start=a * speed, end=b * speed, shape=shape) for a, b, shape in v["shapes"]]

    def stats(est):
        return {**score.notes(tab, fit, {"notes": est}), **exact(ref, window(tab, fit, est), fit)}

    out, detail = {}, {}
    for mode in ("base", "mild", "strong", "local", "high", "open", "track", "ring", "bass", "follow"):
        if mode in ("track", "ring", "bass", "follow"):
            cost = hand.follow(notes, costs, strings, segments if mode in ("ring", "follow") else [],
                               attacks if mode in ("bass", "follow") else np.zeros_like(attacks))
        else:
            cost = costs if mode == "base" else adjust(notes, costs, strings, mode)
        est = [dict(n, pitch=n["pitch"] + by, start=n["start"] / speed) for n in original(notes, cost, strings)]
        out[mode] = stats(est)
        if mode == "follow" and tuple(v["open"]) == score.opens(tabs.main_guitar(tab)):
            detail = positions(ref, fit, window(tab, fit, v["notes"]), window(tab, fit, est))
    if out["base"] != stats(v["notes"]):
        raise ValueError(f"Placement replay failed: {song.id}")
    return out, detail, who(song.artist)


if __name__ == "__main__":
    start = perf_counter()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        results = [r for r in pool.map(screen, catalog.train_songs()) if r]
    rows = [r for r, _, _ in results]
    for mode in rows[0]:
        print(mode, {m: round(100 * np.mean([r[mode][m] for r in rows if m in r[mode]]), 2)
                     for m in ("notes_p", "notes_r", "notes_f", "tab_p", "tab_r", "tab_f", "string", "fret")})
        change = np.array([r[mode]["tab_r"] - r["base"]["tab_r"] for r in rows]) * 100
        print("wins losses", sum(change > 0), sum(change < 0), "min median max", np.percentile(change, [0, 50, 100]))
    by_artist = defaultdict(list)
    for _, detail, artist in results:
        by_artist[artist].extend(v for k, v in detail.items() if isinstance(k, int))
    for label in ("low", "high"):
        values = [d[label] for _, d, _ in results if label in d]
        if values:
            print(label, len(values), "before/after", (100 * np.mean(values, axis=0)).round(2))
    means = [np.mean(v, axis=0) for v in by_artist.values() if v]
    if means:
        print("same pitch", len(means), "artists", sum(map(len, by_artist.values())),
              "groups, before low/high, after low/high", (100 * np.mean(means, axis=0)).round(2))
    print("wall", perf_counter() - start)
