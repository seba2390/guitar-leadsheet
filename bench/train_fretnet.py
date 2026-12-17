"""Train and score FretNet (leadsheet/fretnet.py) on GuitarSet.

    python -m bench.train_fretnet prep                         # CQTs, cached
    python -m bench.train_fretnet train --train 00,01 --val 02 --epochs 40 --out run.pt
    python -m bench.train_fretnet score --weights run.pt --players 03,04,05

Scores: notes (onset F, pitch), tab (onset F, pitch and string), the string of
matched notes, and chord shapes on the true chord segments of the comping
takes (per string, the fret the network hears most), as bench/voicing_lab.py
scores them. Runs on the DGX (CUDA); the Mac only needs the trained weights.
"""
import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from leadsheet import fretnet as fn

ROOT = Path(__file__).resolve().parent
TRACKS = ROOT / "data" / "guitarset" / "tracks"
CQT = ROOT / "data" / "guitarset" / "cqt"


TONES = ("drive", "fuzz", "bright", "dark", "verb")


def tone(y, kind, rng):
    """Electric-guitar-like versions of a clean recording: amp drive, fuzz, a
    bright or dark cabinet, a room. Audio at fn.SR."""
    from scipy import signal

    if kind == "drive":
        g = rng.uniform(3, 10)
        y = np.tanh(g * y) / np.tanh(g)
        b, a = signal.butter(2, rng.uniform(2500, 5000), "low", fs=fn.SR)
        y = signal.lfilter(b, a, y)
    elif kind == "fuzz":
        g = rng.uniform(15, 40)
        y = np.clip(g * y, -1, 1)
        b, a = signal.butter(2, [rng.uniform(80, 150), rng.uniform(3000, 4500)], "band", fs=fn.SR)
        y = signal.lfilter(b, a, y)
    elif kind == "bright":
        b, a = signal.butter(1, rng.uniform(800, 2000), "high", fs=fn.SR)
        y = y + rng.uniform(0.5, 1.5) * signal.lfilter(b, a, y)
    elif kind == "dark":
        b, a = signal.butter(4, rng.uniform(1200, 2500), "low", fs=fn.SR)
        y = signal.lfilter(b, a, y)
    elif kind == "verb":
        n = int(rng.uniform(0.3, 1.2) * fn.SR)
        ir = rng.standard_normal(n) * np.exp(-np.arange(n) / (n / 6))
        ir[0] = 8.0
        y = signal.fftconvolve(y, ir)[:len(y)]
    return (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)


def _prep_one(d):
    import librosa

    out = CQT / f"{d.name}.npy"
    y = None
    if not out.exists():
        np.save(out, fn.cqt(d / "audio.wav"))
    rng = np.random.default_rng(abs(hash(d.name)) % 2**32)
    for k in TONES:
        o = CQT / f"{d.name}@{k}.npy"
        if o.exists():
            continue
        if y is None:
            y, _ = librosa.load(str(d / "audio.wav"), sr=fn.SR, mono=True)
        c = np.abs(librosa.cqt(tone(y, k, rng), sr=fn.SR, hop_length=fn.HOP,
                               fmin=librosa.midi_to_hz(fn.FMIN_MIDI), n_bins=fn.N_BINS,
                               bins_per_octave=fn.BINS_PER_OCT))
        np.save(o, np.log1p(10.0 * c).T.astype(np.float32))
    return d.name


def prep(jobs=16):
    CQT.mkdir(parents=True, exist_ok=True)
    tracks = sorted(d for d in TRACKS.iterdir() if (d / "audio.wav").exists())
    with Pool(jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(_prep_one, tracks)):
            if i % 50 == 0:
                print(i, "/", len(tracks), flush=True)


def load(players, tones=False):
    """(name, cqt, truth) per take; with tones, a list of CQTs per take: the
    clean one and its electric versions."""
    out = []
    for d in sorted(TRACKS.iterdir()):
        if d.name.split("_")[0] in players and (CQT / f"{d.name}.npy").exists():
            truth = json.loads((d / "truth.json").read_text())
            x = np.load(CQT / f"{d.name}.npy")
            if tones:
                x = [x] + [np.load(CQT / f"{d.name}@{k}.npy") for k in TONES
                           if (CQT / f"{d.name}@{k}.npy").exists()]
            out.append((d.name, x, truth))
    return out


def load_synth(pools):
    """Synthetic chord clips (bench/chord_synth.py): (name, cqt, {"notes"})."""
    out = []
    for pool in pools:
        d = ROOT / "data" / "chord_synth" / pool
        for f in sorted(d.glob("*.npy")):
            out.append((f.stem, np.load(f).astype(np.float32),
                        {"notes": json.loads(f.with_suffix(".json").read_text())}))
    return out


def batches(data, length, batch, steps, synth=None, p_synth=0.0):
    """Random chunks with pitch-shift augmentation (a semitone is 2 CQT bins);
    a share p_synth of them from the synthetic chord clips."""
    bpo = fn.BINS_PER_OCT // 12
    for _ in range(steps):
        xs, cs, os_ = [], [], []
        while len(xs) < batch:
            if synth and random.random() < p_synth:
                _, x, truth = random.choice(synth)
                lab = fn.labels(truth["notes"], len(x), 0)
                if len(x) < length:
                    pad = length - len(x)
                    x = np.pad(x, ((0, pad), (0, 0)))
                    lab = (np.pad(lab[0], ((0, pad), (0, 0))), np.pad(lab[1], ((0, pad), (0, 0))))
                a = random.randrange(0, len(x) - length + 1)
                xs.append(x[a:a + length] * random.uniform(0.7, 1.3))
                cs.append(lab[0][a:a + length])
                os_.append(lab[1][a:a + length])
                continue
            _, x, truth = random.choice(data)
            if isinstance(x, list):  # clean half the time, else an electric tone
                x = x[0] if random.random() < 0.5 or len(x) == 1 else random.choice(x[1:])
            if len(x) <= length:
                continue
            a = random.randrange(0, len(x) - length)
            shift = random.choice([-2, -1, 0, 0, 0, 1, 2])
            lab = fn.labels(truth["notes"], len(x), shift)
            if lab is None:
                shift, lab = 0, fn.labels(truth["notes"], len(x), 0)
            xc = x[a:a + length]
            if shift:
                xc = np.roll(xc, shift * bpo, axis=1)
                if shift > 0:
                    xc[:, :shift * bpo] = 0
                else:
                    xc[:, shift * bpo:] = 0
            xc = xc * random.uniform(0.7, 1.3)  # loudness
            xs.append(xc)
            cs.append(lab[0][a:a + length])
            os_.append(lab[1][a:a + length])
        yield np.stack(xs), np.stack(cs), np.stack(os_)


def train(args):
    import torch
    from torch import nn

    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load(set(args.train.split(",")), tones=args.tones)
    va = load(set(args.val.split(","))) if args.val else []
    sy = load_synth(args.synth.split(",")) if args.synth else None
    print(f"train {len(tr)} tracks, val {len(va)}, synthetic {len(sy or [])}", flush=True)
    net = fn.build(hidden=args.hidden, ch=args.ch).to(dev)
    if args.init:
        net.load_state_dict(torch.load(args.init, map_location=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * args.steps)
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0, device=dev))
    best = -1
    for ep in range(args.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for x, c, o in batches(tr, args.length, args.batch, args.steps, sy, args.p_synth):
            x, c, o = (torch.from_numpy(v).to(dev) for v in (x, c, o))
            f, on = net(x)
            loss = ce(f.reshape(-1, fn.N_CLASSES), c.reshape(-1)) + bce(on, o)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item()
        msg = f"epoch {ep + 1:3d} loss {tot / args.steps:.4f} {time.time() - t0:.0f}s"
        if va and ((ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs):
            sc = evaluate(net, va, dev)
            msg += "  " + " ".join(f"{k} {v:.3f}" for k, v in sc.items())
            crit = sc.get("v_runs_shape_exact", 0.0) + sc["tab_f"]
            if crit > best:
                best = crit
                torch.save(net.state_dict(), args.out.replace(".pt", "-best.pt"))
        print(msg, flush=True)
        torch.save(net.state_dict(), args.out)


def run_net(net, x, dev):
    import torch

    with torch.no_grad():
        f, o = net(torch.from_numpy(x).unsqueeze(0).to(dev))
        return torch.softmax(f, -1)[0].cpu().numpy(), torch.sigmoid(o)[0].cpu().numpy()


def evaluate(net, data, dev, **decode):
    from bench import metrics

    net.eval()
    agg = {}
    shape_rows = []
    for name, x, truth in data:
        frets, onsets = run_net(net, x, dev)
        est = fn.notes(frets, onsets, **decode)
        sc = metrics.note_scores(truth["notes"], est)
        sc["tab_f"] = tab_f(truth["notes"], est)
        for k, v in sc.items():
            if v == v:
                agg.setdefault(k, []).append(v)
        if name.endswith("_comp"):
            gt = metrics.gt_shapes(truth["notes"], truth["chords_performed"])
            segs, probs = [], []
            for s, e, lab, shape in gt:
                if sum(f is not None for f in shape) < 2 or lab == "N":
                    continue
                p = fn.shape_probs(frets, s, e)
                if p is not None:
                    probs.append(p)
                    segs.append((s, e, lab, shape))
            runs = [(s, e, fn.shape_runs(fr_, s, e)) for (s, e, _, _), fr_ in zip(segs, [frets] * len(segs))]
            vr = metrics.voicing_scores(segs, runs)
            if vr:
                shape_rows.append({"runs_" + k: v for k, v in vr.items()})
            for th in PLAYED:
                ests = [(s, e, fn.shape_from_probs(p, th)) for (s, e, _, _), p in zip(segs, probs)]
                vs = metrics.voicing_scores(segs, ests)
                if vs:
                    shape_rows.append({f"{k}@{th}": v for k, v in vs.items()})
    out = {k: float(np.mean(v)) for k, v in agg.items()}
    keys = sorted({k for r in shape_rows for k in r})
    for k in keys:
        out["v_" + k] = float(np.mean([r[k] for r in shape_rows if k in r]))
    net.train()
    show = ["note_f", "tab_f", "string_acc_matched", "v_runs_shape_exact", "v_runs_pitchset", "v_runs_string_acc"]
    show += [f"v_{m}@{th}" for th in PLAYED for m in ("pitchset", "shape_exact")]
    return {k: out[k] for k in show if k in out}


PLAYED = (0.1, 0.2, 0.35, 0.5)


def tab_f(ref, est):
    """Onset F-measure where a note must also be on the right string."""
    import mir_eval

    if not est or not ref:
        return 0.0

    def enc(ns):
        iv = np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in ns])
        hz = mir_eval.util.midi_to_hz(np.array([n["pitch"] + 0.2 * n["string"] for n in ns], float))
        return iv, hz
    ri, rp = enc(ref)
    ei, ep = enc(est)
    # a fifth of a semitone per string apart: within the 50-cent tolerance only
    # when the string matches too (pitch differs by whole semitones otherwise)
    m = mir_eval.transcription.match_notes(ri, rp, ei, ep, offset_ratio=None, pitch_tolerance=9.0)
    p, r = len(m) / len(est), len(m) / len(ref)
    return 2 * p * r / (p + r) if p + r else 0.0


def score(args):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = fn.build(hidden=args.hidden, ch=args.ch).to(dev)
    net.load_state_dict(torch.load(args.weights, map_location=dev))
    data = load(set(args.players.split(",")))
    decode = {k: float(v) for k, v in (a.split("=", 1) for a in args.decode)}
    if "min_frames" in decode:
        decode["min_frames"] = int(decode["min_frames"])
    print(json.dumps(evaluate(net, data, dev, **decode)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "score"])
    ap.add_argument("--train", default="00,01,02")
    ap.add_argument("--val", default="")
    ap.add_argument("--players", default="03,04,05")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--length", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--out", default="fretnet.pt")
    ap.add_argument("--weights", default=str(fn.WEIGHTS))
    ap.add_argument("--decode", nargs="*", default=[])
    ap.add_argument("--tones", action="store_true", help="train on electric versions too")
    ap.add_argument("--synth", default="", help="synthetic chord pools, comma-separated")
    ap.add_argument("--p_synth", type=float, default=0.5)
    ap.add_argument("--init", default="", help="start from these weights")
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--ch", type=int, default=48)
    a = ap.parse_args()
    {"prep": lambda: prep(), "train": lambda: train(a), "score": lambda: score(a)}[a.cmd]()
