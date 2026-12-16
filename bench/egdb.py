"""EGDB, a second test set for notes, strings and frets (electric guitar).

Chen et al., "Towards Automatic Transcription of Polyphonic Electric Guitar
Music: A New Dataset and a Multi-Loss Transformer Model", ICASSP 2022
(https://ss12f32v.github.io/Guitar-Transcription). 240 takes recorded with a
hexaphonic pickup, labelled as one MIDI track per string, rendered direct-in
and through several amps. No licence is stated, so it is only used here, as a
private test set: nothing of it is trained on or redistributed.

    python -m bench.egdb prep  --root data/egdb/EGDB       # tracks + CQTs
    python -m bench.egdb score --tone DI --weights fretnet.pt
    python -m bench.egdb baseline --tone DI                 # Basic Pitch + tab.assign

Scores: note F (onset, pitch), tab F (onset, pitch and string), the string of
matched notes, and on frames where 3+ strings sound, how often the network's
fret on every string matches (chord frames).
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from leadsheet import fretnet as fn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "egdb"


def _convert(job):
    src, tone, label = job
    import pretty_midi

    name = Path(label).stem
    notes = []
    insts = pretty_midi.PrettyMIDI(label).instruments
    names = [i.name for i in insts]
    if names == [""] * 6:
        names = ["1", "2", "3", "4", "5", "6"]  # unnamed: six tracks in string order
    if sorted(names) != ["1", "2", "3", "4", "5", "6"]:
        return None  # fewer tracks and no names: which string is which is unknown
    for inst, nm in zip(insts, names):
        s = 6 - int(nm)
        for x in inst.notes:
            f = x.pitch - fn.TUNING[s]
            if not 0 <= f < fn.N_FRETS:
                return None  # another tuning
            notes.append({"start": x.start, "end": x.end, "pitch": x.pitch, "string": s, "fret": f})
    wav = Path(src) / f"audio_{tone}" / f"{name}.wav"
    if not wav.exists() or not notes:
        return None
    d = OUT / "tracks" / f"{tone}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    notes.sort(key=lambda n: (n["start"], n["string"]))
    (d / "truth.json").write_text(json.dumps({"notes": notes}))
    cq = d / "cqt.npy"
    if not cq.exists():
        np.save(cq, fn.cqt(wav))
    link = d / "audio.wav"
    if not link.exists():
        link.symlink_to(wav.resolve())
    return d.name


def prep(root, tones, jobs=16):
    root = Path(root)
    labels = sorted((root / "audio_label").glob("*.mid*"))
    work = [(str(root), t, str(lab)) for t in tones for lab in labels]
    with Pool(jobs) as pool:
        done = [r for r in pool.imap_unordered(_convert, work) if r]
    print(f"{len(done)} of {len(work)} takes kept")


def tracks(tone):
    for d in sorted((OUT / "tracks").glob(f"{tone}_*")):
        if (d / "cqt.npy").exists():
            yield d, json.loads((d / "truth.json").read_text())


def chord_frames(truth_notes, n_frames):
    lab = fn.labels(truth_notes, n_frames)
    return lab[0] if lab is not None else None


def scores(truth, est, est_cls=None, n_frames=None):
    from bench import metrics
    from bench.train_fretnet import tab_f

    sc = metrics.note_scores(truth, est)
    sc["tab_f"] = tab_f(truth, est)
    if est_cls is not None:
        ref = chord_frames(truth, n_frames)
        if ref is not None:
            m = (ref > 0).sum(1) >= 3
            if m.any():
                sc["chord_frame_exact"] = float((ref[m] == est_cls[m]).all(1).mean())
                sc["chord_frame_strings"] = float((ref[m] == est_cls[m]).mean())
    return sc


def _avg(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: round(float(np.nanmean([r.get(k, np.nan) for r in rows])), 3) for k in keys}


def score(args):
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = fn.build().to(dev)
    net.load_state_dict(torch.load(args.weights, map_location=dev))
    net.eval()
    rows = []
    for d, truth in tracks(args.tone):
        x = np.load(d / "cqt.npy")
        with torch.no_grad():
            f, o = net(torch.from_numpy(x).unsqueeze(0).to(dev))
            frets = torch.softmax(f, -1)[0].cpu().numpy()
            ons = torch.sigmoid(o)[0].cpu().numpy()
        if args.hybrid:  # Basic Pitch's notes, FretNet's strings
            bp = json.loads((d / "bp_notes.json").read_text())
            est = fn.assign_strings(bp, frets)
        else:
            est = fn.notes(frets, ons)
        cls = np.where(frets[..., 0] > 1 - args.played, 0, frets[..., 1:].argmax(-1) + 1)
        rows.append(scores(truth["notes"], est, cls, len(x)))
    print(args.tone, len(rows), "takes", json.dumps(_avg(rows)))


def _baseline_one(job):
    d, = job
    import contextlib
    import io

    from basic_pitch.inference import predict

    from leadsheet import tab

    truth = json.loads((Path(d) / "truth.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, events = predict(str(Path(d) / "audio.wav"), onset_threshold=0.5, frame_threshold=0.3,
                               minimum_note_length=60, minimum_frequency=70.0, maximum_frequency=1400.0)
    notes = sorted(({"start": float(s), "end": float(e), "pitch": int(p), "amp": float(a)}
                    for s, e, p, a, *_ in events), key=lambda n: (n["start"], n["pitch"]))
    (Path(d) / "bp_notes.json").write_text(json.dumps(notes))
    est = tab.assign(notes) if notes else []
    return scores(truth["notes"], est)


def baseline(args):
    work = [(str(d),) for d, _ in tracks(args.tone)]
    with Pool(args.jobs) as pool:
        rows = list(pool.imap_unordered(_baseline_one, work))
    print(args.tone, len(rows), "takes (Basic Pitch + tab.assign)", json.dumps(_avg(rows)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "score", "baseline"])
    ap.add_argument("--root", default=str(OUT / "EGDB"))
    ap.add_argument("--tones", default="DI,Ftwin,JCjazz")
    ap.add_argument("--tone", default="DI")
    ap.add_argument("--weights", default=str(fn.WEIGHTS))
    ap.add_argument("--played", type=float, default=0.5)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--hybrid", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prep":
        prep(a.root, a.tones.split(","))
    else:
        {"score": score, "baseline": baseline}[a.cmd](a)
