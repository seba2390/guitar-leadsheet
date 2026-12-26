"""How far up the neck does the part live? Screen final placement with fixed notes and reader."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.guitar import tab as hand
from leadsheet.sound import pitch
from .replay import exact, window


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
        v = score.view(run.analyze(song.id, dict(cache_pictures="1", **{k: str(x) for k, x in run.models(song).items()})))
    notes, costs, strings = stages[0]
    ref = tabs.main_guitar(tab).notes
    cents = int((run.folder(song.id) / "cents.txt").read_text())
    speed = pitch.speed(cents) if abs(cents) >= pitch.MIN_CENTS else 1.
    by = v["open"][0] - strings[0]

    def stats(est):
        return {**score.notes(tab, fit, {"notes": est}), **exact(ref, window(tab, fit, est), fit)}

    out = {}
    for mode in ("base", "mild", "strong", "local", "high", "open"):
        cost = costs if mode == "base" else adjust(notes, costs, strings, mode)
        est = [dict(n, pitch=n["pitch"] + by, start=n["start"] / speed) for n in original(notes, cost, strings)]
        out[mode] = stats(est)
    if out["base"] != stats(v["notes"]):
        raise ValueError(f"Placement replay failed: {song.id}")
    return out


if __name__ == "__main__":
    start = perf_counter()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        rows = [r for r in pool.map(screen, catalog.train_songs()) if r]
    for mode in rows[0]:
        print(mode, {m: round(100 * np.mean([r[mode][m] for r in rows if m in r[mode]]), 2)
                     for m in ("notes_p", "notes_r", "notes_f", "tab_p", "tab_r", "tab_f", "string", "fret")})
        change = np.array([r[mode]["tab_r"] - r["base"]["tab_r"] for r in rows]) * 100
        print("wins losses", sum(change > 0), sum(change < 0), "min median max", np.percentile(change, [0, 50, 100]))
    print("wall", perf_counter() - start)
