"""Compare trained judges on confirmed validation recordings, reporting only totals.

python -m models.tuningnet.validation --prepare --jobs 6
python -m models.tuningnet.validation hears2+chromagram+lownet hard3+chromagram+lownet

Each fold listens independently. Average the five judgments, then apply one set of
weights fitted on out-of-fold train predictions. Keep validation outside vote.songs().
"""
import argparse
import json
import os
from multiprocessing import get_context

import numpy as np
import torch

from benchmark import catalog, recordings, run, score, tabs
from leadsheet.guitar import tuningnet
from ..common.folds import FOLDS
from ..stringnet import data
from . import clues, combine, lownet, rules, songs, spectra, train, vote, ways

CACHE = data.FOLDER / "tuning-validation"


def available():
    links = recordings.links()
    return [s for s in catalog.load() if s.split == "validation" and s.traits == "file"
            and links.get(s.id, {}).get("confidence") == "confirmed" and recordings.audio_of(s.id)]


def prepare(song):
    _, heard = songs.measured(song)
    x, faster = spectra.measured(song)
    np.savez(CACHE / f"{song.id}.npz", **heard, x=x.astype(np.float16), faster=faster)


def fitted(recipe, training, hold=5.):
    """Coefficients in the original units. The spread and weights both come from train."""
    features = [combine.widened(combine.signs(name, training)) for name in recipe.split("+")]
    return fit_features(training, features, hold)


def fit_features(training, features, hold=5.):
    at = {tuple(o): k for k, o in enumerate(ways.WAYS)}
    target = np.array([at.get(tuple(d["opens"]), -1) for d in training])
    base = np.stack([ways.finder(d["finder"]) for d in training])
    x = np.concatenate([*features, np.broadcast_to(ways.USUAL, base.shape)[..., None]], 2)
    valid = target >= 0
    return rules.fitted(x[valid], target[valid], base[valid], hold)


def listeners(names, training, device, full=False):
    """Load each judge with its corresponding low-note model and ear normalization."""
    config = {n: json.loads((train.RUNS / n / "setup.json").read_text()) for n in names}
    ears = {c["ear"] for c in config.values()}
    if len(ears) > 1:
        raise ValueError("Compare judges trained with the same ear")
    ear = next(iter(ears), None)
    means = None
    if ear:
        means = np.stack([np.log(np.maximum(vote.heard(ear, d, device), 1e-6)).mean(0) for d in training])

    def load(net, name, file):
        net.load_state_dict(torch.load(train.RUNS / name / file, map_location="cpu", weights_only=True))
        return net.to(device).eval()

    def judges(file):
        return {n: load(tuningnet.Judge(*c["size"], sound=not c["deaf"]), n, file) for n, c in config.items()}

    models = []
    for k in range(FOLDS):
        file = f"fold{k}.pt"
        usual = None
        if means is not None:
            known = means if full else means[[d["fold"] != k for d in training]]
            usual = known.mean(0)
        models.append((k, load(tuningnet.LowNet(), "lownet", file), ear, usual, {} if full else judges(file)))
    return models, judges("all.pt") if full else {}


def predict(song, models, device):
    with np.load(CACHE / f"{song.id}.npz") as f:
        d = dict(f)
    x, faster = d.pop("x").astype(np.float32), float(d.pop("faster"))
    signs = {"chromagram": clues.chroma(x), "histogram": clues.histogram(d),
             "ring": clues.rings(d, x, spectra.STEP, faster), "raw": clues.low_lines(x)}
    folds, full = models
    parts, ears, lows = {}, [], []
    for k, low, ear, usual, judges in folds:
        heard = low.hears(x).astype(np.float16)
        parts.setdefault("lownet", []).append(tuningnet.low_notes(heard))
        if ear:
            d["fold"] = k
            d["ear"] = tuningnet.beyond(np.log(np.maximum(vote.heard(ear, d, device), 1e-6)), usual)
            d["whose"] = tuningnet.whose(heard.astype(np.float32), d["rows"], faster)
            d["string"] = np.full(len(d["rows"]), -1)   # no reference strings at inference
            if full:
                ears.append(d["ear"])
                lows.append(d["whose"])
            for name, net in judges.items():
                parts.setdefault(name, []).append(train.judged(net, d).mean(0)[:, None])
    if full:
        d["ear"], d["whose"] = np.mean(ears, 0), np.mean(lows, 0)
        for name, net in full.items():
            signs[name] = train.judged(net, d).mean(0)[:, None]
    for name, values in parts.items():
        signs[name] = combine.widened(np.mean(values, 0)[None])[0]
    return ways.finder(d["finder"]), signs


def report(name, scores, target, base):
    order = np.argsort(-scores, 1)
    right = order[:, 0] == target
    top2 = (order[:, :2] == target[:, None]).any(1)
    top3 = (order[:, :3] == target[:, None]).any(1)
    old = base.argmax(1) == target
    valid = target >= 0

    def correct(x):
        return x[valid, target[valid]] - np.logaddexp.reduce(x[valid], 1)
    delta = correct(scores) - correct(base)
    gain = f"{delta.mean():+.4f}" if len(delta) else "unavailable"
    print(f"{name}: {right.sum()}/{len(target)}, top 2 {top2.sum()}, top 3 {top3.sum()}, +{(right & ~old).sum()} -{(old & ~right).sum()}, "
          f"mean log probability change {gain} on {valid.sum()} songs")


def evaluate(recipes, validation, full=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    training = vote.songs()
    links = recordings.links()
    allowed = {s.id for s in catalog.train_songs() if links.get(s.id, {}).get("confidence") == "confirmed"}
    eligible = {s.id for s in available()}
    if any(d["id"] not in allowed for d in training) or any(s.id not in eligible for s in validation):
        raise ValueError("Expected confirmed train songs and a separate validation set")
    weights = {recipe: fitted(recipe, training) for recipe in recipes}
    names = {n for recipe in recipes for n in recipe.split("+") if (train.RUNS / n / "says.npz").exists()}
    models = listeners(names, training, device, full)
    predictions = [predict(song, models, device) for song in validation]
    base = np.stack([old for old, _ in predictions])
    at = {tuple(o): k for k, o in enumerate(ways.WAYS)}
    target = np.array([at.get(score.opens(tabs.main_guitar(tabs.read(catalog.tab_of(s.id)))), -1) for s in validation])
    results = {"finder": base}
    for recipe, w in weights.items():
        x = np.stack([np.concatenate([*(signs[n] for n in recipe.split("+")), ways.USUAL[:, None]], 1)
                      for _, signs in predictions])
        results[recipe] = base + x @ w
    for name, scores in results.items():
        report(name, scores, target, base)
    return results


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("recipes", nargs="*")
    ask.add_argument("--prepare", action="store_true")
    ask.add_argument("--all", action="store_true", help="average the five listeners' inputs to one judge trained on all train songs")
    ask.add_argument("--jobs", type=int, default=6)
    args = ask.parse_args()
    validation = available()
    if not validation:
        raise SystemExit("No confirmed validation recordings here")
    if args.prepare:
        CACHE.mkdir(parents=True, exist_ok=True)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        spawn = get_context("spawn")
        with spawn.Pool(args.jobs, run._start, (spawn.Semaphore(2),)) as pool:
            for n, _ in enumerate(pool.imap_unordered(prepare, validation), 1):
                print(f"{n}/{len(validation)} recordings", flush=True)
        return
    if not args.recipes:
        ask.error("give recipes or --prepare")
    evaluate(args.recipes, validation, args.all)


if __name__ == "__main__":
    main()
