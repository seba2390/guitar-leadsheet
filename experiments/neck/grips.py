"""Train-only diagram screen with automatic tuning and isolated fold models."""
import argparse
from contextlib import nullcontext
import time
from unittest.mock import patch

import numpy as np
import torch

from benchmark import catalog, run, score
from experiments.clean import paired
from leadsheet.guitar import shapes, voicing, tuning


def choices(strings, reach=14):
    """Frets reachable from each hand position, including ringing open strings."""
    grips = []
    for pos in range(1, reach+1):
        choices = [-1, 0, pos, pos+1, pos+2] + ([pos+3] if pos <= 3 else [])
        v = np.stack(np.meshgrid(*([choices]*6)), -1).reshape(-1, 6)
        on = v >= 0
        use = (on.sum(1) >= 3) & ((v == pos).any(1) | ((v <= 0).all(1) & (pos == 1)))
        # Count a barre only where a lower fret or open string doesn't interrupt it.
        barre = (v == pos).sum(1)
        across = (v == pos).cumsum(1)
        works = ~((v == 0) & (across > 0) & (across < barre[:,None])).any(1)
        use &= (v > 0).sum(1) - works * np.maximum(barre - 1, 0) <= 4
        grips.append(v[use])
    g = np.concatenate(grips).astype(np.int16)
    on = g >= 0
    at = np.arange(6)
    first, last = np.where(on, at, 6).min(1), np.where(on, at, -1).max(1)
    holes = last - first + 1 - on.sum(1)
    # Give a unison credit for one pitch.
    pitches = np.zeros((len(g), len(voicing.PITCHES)), np.float32)
    i, j = np.where(on)
    p = g[i,j]+np.array(strings)[j]-voicing.LOW
    ok = (p >= 0) & (p < pitches.shape[1])
    pitches[i[ok], p[ok]] = 1.
    unique = pitches.sum(1)
    position = np.where(g > 0, g, 30).min(1)
    position[position == 30] = 0
    stretch = np.maximum(0, g.max(1)-position-2)
    prior = .12*(g==0).sum(1) - .18*holes - .025*position - .08*stretch - .15*(on.sum(1)-unique)
    use = (unique >= 3) & (holes <= 1)
    return g[use], pitches[use], prior[use].astype('f')


def library(strings):
    g, pitches = shapes.library(strings)
    mask = np.zeros((len(g), len(voicing.PITCHES)), np.float32)
    i, j = np.where((pitches >= voicing.LOW) & (pitches < voicing.HIGH))
    mask[i, pitches[i, j] - voicing.LOW] = 1
    return g, mask, shapes.shape_tables(strings)[3].astype(np.float32)


def propose(p, strings, source):
    g, mask, prior = source(strings)
    counts = mask.sum(1)
    print("grips", len(g), "chords", len(p), flush=True)
    for start in range(0, len(p), 32):
        v = p[start:start+32].astype('f')
        mass = v @ mask.T
        expected = mass / np.maximum(v.sum(1, keepdims=True) + counts - mass, .01)
        penalties = (0, .025, .10) if source is library else (0, .10, .35)
        yield {f"{source.__name__} {penalty}": g[(expected + penalty * prior).argmax(1)]
               for penalty in penalties}


def measure(song):
    if song.split != "train":
        raise ValueError("Train only")
    tab, fit, _ = run.lined_up(song.id)
    models = {k: str(v) for k,v in run.models(song).items()}
    keep = {}
    chances = voicing.chances

    def capture(*args):
        keep["p"] = chances(*args)
        return keep["p"]

    start = time.monotonic()
    with patch.object(voicing, "chances", capture):
        got = run.analyze(song.id, {**models, "cache_pictures": "1", "string_model": "off", "nn_device": "cpu"})
    result = score.view(got)
    elapsed = time.monotonic()-start
    strings = tuning.Guitar(result["open"]).strings
    print("engine", round(elapsed, 2), "s", strings, "voice", round(got["meta"]["timings"]["voicings"],2))
    t = time.monotonic()
    before = score.voicings(tab, fit, result)
    variants = {"original": before}
    if not before or "p" not in keep:
        return variants
    for source in (choices, library):
        chunks = list(propose(keep["p"], strings, source))
        for name in chunks[0]:
            rows = np.concatenate([d[name] for d in chunks])
            diagrams = [(a, b, [int(k) if k >= 0 else None for k in row]) for (a, b, _), row in zip(result["shapes"], rows)]
            variants[name] = score.voicings(tab, fit, {**result, "shapes": diagrams})
    print("screen", round(time.monotonic()-t, 3), "s", {k: np.round(list(v.values()), 3).tolist() for k,v in variants.items()})
    return variants


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int)
    p.add_argument("--standard", action="store_true", help="Check standard intervals instead")
    args = p.parse_args()
    torch.set_num_threads(1)
    run._start(nullcontext())
    reference = paired.read("expanded92", {s.id: s for s in catalog.load() if s.split in ("train", "validation")})
    from leadsheet.guitar import resonance, tuningnet
    from .relative import maps
    train = []
    for song, d in zip(catalog.train_songs(), maps()):
        if "shape" not in reference[song.id]:
            continue
        r = resonance.scores(d["x"], tuningnet.load(run.models(song)["tuning_ear"]))
        g = resonance.GUITARS[r.argmax()]
        if (g.strings == tuning.STANDARD) == args.standard:
            train.append(song)
    rows = [measure(song) for song in train[:args.limit]]
    for metric in ("shape", "voicing_notes"):
        print(metric, {k: round(100*np.mean([row[k][metric] for row in rows]), 2) for k in rows[0]})
