"""The unchanged engine on stems that Stem Fission made or helped to make. Decoding and all learned models stay as they are.

python -m experiments.fission.replay TAG NAME:voc NAME:chain ... [--set train] [--only IDS] [--jobs 6]

NAME is a folder of `separate.py`, or `demucs`: the control, the same with the "other" of Demucs' four-source model. The ways of using its stems:
  voc     the recording without its voice, in place of Demucs' (what the notes, chords and FretNet hear)
  chain   the six-source model's guitar, heard in its "other" instead of in the recording
  band    the same, heard in the recording without voice and drums (a low guitar may have gone to the bass)
  blend   the mean of `chain` and the six-source guitar of the recording
  vocband `voc` and `band` together; vocchain `voc` and `chain`, and its bass and other for what lies low
  other   its "other" is everything: no voice, drums or bass, and `chain`
NAME:WAY@notes: only the note chooser hears these stems, all else hears Demucs'. NAME:WAY@tuning: all but the tuning."""
import argparse
import json
import multiprocessing as mp
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmark import catalog, run, score, tabs
from benchmark.admission.isolated import who

SHOWN = ("notes_p", "notes_r", "notes_f", "main_f", "tab_r", "tab_f", "fret", "string", "shape", "voicing", "voicing_notes",
         "root", "majmin", "sevenths", "key", "tuning", "capo", "tempo", "meter", "beat_f", "downbeat_f")


def read(path):
    import soundfile as sf
    return sf.read(str(path), dtype="float32", always_2d=True)[0]


def write(path, y, rate=44100):
    import soundfile as sf
    part = path.with_name(path.name + ".part")
    sf.write(str(part), y, rate, format="WAV", subtype="FLOAT")
    part.replace(path)


def demucs_other(root, path):
    import torch
    from leadsheet.sound import separate
    nets, counts = separate._separator("htdemucs")
    y, middle, spread = separate._evened(root / "mix.wav")
    only = torch.tensor([float(x == "other") for x in nets[0].sources])
    sound = sum(separate._overlapped(net.to("cuda"), y, (only * n)[None], "cuda", 8)[0] for net, n in zip(nets, counts))
    path.parent.mkdir(parents=True, exist_ok=True)
    write(path, (sound * spread).numpy().T)


def guitar_of(folder, name, root):
    """The six-source guitar heard in a mix of Stem Fission's stems, made once."""
    from leadsheet.sound import separate
    path = folder / f"guitar-{name}.wav"
    if not path.exists():
        if folder.name == "demucs" and not (folder / "other.wav").exists():
            demucs_other(root, folder / "other.wav")
        source = folder / "other.wav"
        if name == "band":
            source = folder / "band.wav"
            write(source, read(root / "mix.wav") - read(folder / "vocals.wav") - read(folder / "drums.wav"))
        separate._only_guitar(source, path, "cuda")
    return path


def stems(root, name, way, into):
    """Writes no_vocals.wav, alone.wav and low.wav of this way."""
    from leadsheet.sound import separate
    from scipy.signal import resample_poly
    old, new = root / "stems/htdemucs/mix", root / "fission" / name
    for f in ("no_vocals.wav", "alone.wav", separate.LOW):
        shutil.copyfile(old / f, into / f)
    if way in ("voc", "vocband", "vocchain"):
        write(into / "no_vocals.wav", read(root / "mix.wav") - read(new / "vocals.wav"))
    if way == "other":
        write(into / "no_vocals.wav", read(new / "other.wav"))
    if way in ("chain", "vocchain", "other"):
        shutil.copyfile(guitar_of(new, "chain", root), into / "alone.wav")
    if way in ("band", "vocband"):
        shutil.copyfile(guitar_of(new, "band", root), into / "alone.wav")
    if way == "blend":
        write(into / "alone.wav", (read(guitar_of(new, "chain", root)) + read(old / "alone.wav")) / 2)
    if way in ("vocchain", "other"):
        low = np.stack([read(new / f"{x}.wav").mean(1) for x in ("other", "bass")])
        write(into / separate.LOW, resample_poly(low, 1, 44100 // separate.LOW_RATE, axis=1).T.astype(np.float32), separate.LOW_RATE)


def prepared(root, mode):
    """(folder for what the networks hear, the guitar) of a mode: what they hear in the whole recording is taken over."""
    if mode == "base":
        return root, root / "stems/htdemucs/mix/no_vocals.wav"
    name, way = mode.split(":")
    out = root / "fission" / name / "runs" / way
    if not (out / "ready").exists():
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        stems(root, name, way, out)
        for f in [root / "cents.txt", *(g for x in (*run.SAME[1:], "feat_beats_*.npz", "retuned*/mix.wav") for g in root.glob(x)),
                  *(g for x in (*run.SAME[1:], "feat_beats_*.npz") for g in root.glob(f"retuned*/{x}"))]:
            to = out / f.relative_to(root)
            to.parent.mkdir(exist_ok=True)
            shutil.copyfile(f, to)
        if way in ("chain", "band", "blend"):  # only the guitar alone differs, so what is heard in the rest stays too
            for f in [g for x in ("feat_*.npz", "retuned*/feat_*.npz", "retuned*/guitar.wav") for g in root.glob(x)]:
                if not f.name.startswith("feat_alone_"):
                    shutil.copyfile(f, out / f.relative_to(root))
        (out / "ready").touch()
    return out, out / "no_vocals.wav"


def maps(out, cents):
    """(guitar network, Dettato, both on the guitar alone): what the networks heard in this folder's stems."""
    from leadsheet.sound import features, pitch
    sub = out / f"retuned{cents:+d}" if abs(cents) >= pitch.MIN_CENTS else out
    if not (sub / "feat_alone_dettato.npz").exists():
        features.by_itself(out / "alone.wav" if sub == out else pitch.retune(out / "alone.wav", sub / "alone.wav", cents), sub)
    load = lambda f: {k: v.astype(np.float32) for k, v in np.load(sub / f"feat_{f}.npz").items()}
    return load("guitarnet"), load("dettato_maps"), (load("alone_guitarnet"), load("alone_dettato"))


def hearing(root, mode):
    """(folder, guitar, what to change in the engine) of a mode."""
    from leadsheet.guitar import resonance
    from leadsheet.notes import notechooser
    stems, _, part = mode.partition("@")
    out, guitar = prepared(root, stems)
    if not part:
        return out, guitar, nullcontext()
    cents = int((root / "cents.txt").read_text())
    if part == "notes":
        net, band, alone = maps(out, cents)
        choose = notechooser.choose

        def chosen(net0, band0, second, beats, places, alone0, *rest):
            if alone0 is None:  # the plain notes of the fallback tuning finder
                return choose(net0, band0, second, beats, places, alone0, *rest)
            if net["onset"].shape != net0["onset"].shape:
                raise ValueError("Different clocks")
            return choose(net, band, second, beats, places, alone, *rest)
        return *prepared(root, "base"), patch.object(notechooser, "choose", chosen)
    net, band, alone = maps(root, cents)
    listen = resonance.listen
    return out, guitar, patch.object(resonance, "listen", lambda _a, _n, _b, trained: listen(alone, net, band, trained))


def exact(tab, fit, view):
    ref, a, b = tabs.main_guitar(tab).notes, fit(0.) - .1, fit(tab.duration)
    est = [n for n in view["notes"] if a <= n["start"] <= b]
    pairs = score.match(fit, ref, est)
    right = sum((n.string, n.fret) == (e.get("string"), e.get("fret")) for n, e in pairs)
    both = len(ref) + len(est)
    return dict(main_p=len(pairs) / max(1, len(est)), main_r=len(pairs) / len(ref), main_f=2 * len(pairs) / both,
                tab_p=right / max(1, len(est)), tab_r=right / len(ref), tab_f=2 * right / both)


def measure(job):
    from leadsheet import engine
    song, modes = job
    if song.split == "test":
        raise ValueError("Never the test songs here")
    root, rows = run.folder(song.id), {}
    tab, fit, tight = run.lined_up(song.id)
    options = {k: str(v) for k, v in run.models(song).items()}
    for mode in modes:
        start = perf_counter()
        out, guitar, changed = hearing(root, mode)
        ready = perf_counter()
        with changed:
            view = score.view(engine.analyze_audio(root / "mix.wav", guitar, out, song.id, dict(options), progress=lambda *_: None))
        got = score.score(song, tab, fit, tight, view)
        if tight >= score.TIGHT:
            got.update(exact(tab, fit, view))
        rows[mode] = {"scores": {k: float(v) for k, v in got.items()}, "stems": ready - start, "engine": perf_counter() - ready}
    return song.id, rows


def report(rows, songs, modes, base="base", shown=SHOWN):
    """Song means, and beside each the mean change over artists with its 95% bootstrap interval."""
    print(f"{'':14s}" + "".join(f"{m:>30s}" for m in modes))
    rng = np.random.default_rng(17)
    for metric in shown:
        have = [s for s in songs if all(metric in rows[s.id][m]["scores"] for m in modes)]
        if not have:
            continue
        line = f"{metric:9s}({len(have):2d}) "
        for m in modes:
            v = np.array([100 * rows[s.id][m]["scores"][metric] for s in have])
            cell = f"{v.mean():.1f}"
            if m != base:
                by = {}
                for s, x in zip(have, v):
                    by.setdefault(who(s.artist), []).append(x - 100 * rows[s.id][base]["scores"][metric])
                d = np.array([np.mean(x) for x in by.values()])
                lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
                cell += f" {d.mean():+.1f} [{lo:+.1f},{hi:+.1f}] {sum(d > 1e-6)}/{sum(d < -1e-6)}"
            line += f"{cell:>30s}"
        print(line)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag")
    ap.add_argument("modes", nargs="+")
    ap.add_argument("--set", default="train", choices=("train", "validation"))
    ap.add_argument("--only", type=Path, help="a file of song ids")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--check", help="a result of benchmark.run that `base` must agree with")
    a = ap.parse_args()
    songs = [s for s in catalog.load() if s.split == a.set and (not a.only or s.id in a.only.read_text().split())]
    modes, start = ["base", *a.modes], perf_counter()
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        rows = dict(pool.map(measure, [(s, modes) for s in songs]))
    (run.RESULTS / f"fission-{a.tag}.json").write_text(json.dumps(rows))
    if a.check:
        old = json.loads((run.RESULTS / f"{a.check}.json").read_text())["songs"]
        off = {s: max(abs(v - rows[s]["base"]["scores"][k]) for k, v in old[s]["scores"].items()) for s in rows}
        print("largest difference of base from", a.check, max(off.values()), [s for s, x in off.items() if x > 1e-5])
    report(rows, songs, modes)
    print(f"{perf_counter() - start:.0f} seconds")
