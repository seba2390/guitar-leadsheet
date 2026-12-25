"""The raw spectrum of our train songs: a constant-Q transform, three lines to a semitone, of the guitar alone, of what is left
without voice, drums and bass, and of the bass; and when the tab's guitar plays what.

python -m models.tuningnet.spectra --jobs 30"""
import argparse
import os
from multiprocessing import get_context

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.sound import pitch, separate
from ..stringnet import data
from .songs import HEARD

FOLDER = data.FOLDER / "tuning-spectra"
LOWEST, HIGHEST, PER = 22, 88, 3      # pitches, and lines to a semitone (the middle one is in tune)
HOP = 128                             # at separate.LOW_RATE: 29 ms


def cqt(sound, cents):
    """lines x moments, in dB below the loudest / 80, 1 is loudest"""
    import librosa
    bins = (HIGHEST - LOWEST) * PER
    first = 440 * 2 ** ((LOWEST - 69 - 1 / PER) / 12 + cents / 1200)
    x = abs(librosa.cqt(sound, sr=separate.LOW_RATE, hop_length=HOP, fmin=first, n_bins=bins, bins_per_octave=12 * PER, filter_scale=.7, tuning=0.))
    db = 20 * np.log10(np.maximum(x, 1e-7))
    return db


def picture(song):
    import soundfile as sf
    from scipy.signal import resample_poly
    out = run.RUNS / song.id
    stem = out / "stems" / "htdemucs" / "mix"
    guitar, bass = sf.read(stem / separate.LOW, dtype="float32", always_2d=True)[0].T
    sound, rate = sf.read(stem / separate.ALONE, dtype="float32", always_2d=True)
    alone = resample_poly(sound.mean(1), separate.LOW_RATE, rate)
    cents = int((out / "cents.txt").read_text())
    cents = cents if abs(cents) >= pitch.MIN_CENTS else 0
    x = [cqt(s, cents) for s in (alone, guitar, bass)]
    n = min(v.shape[1] for v in x)
    x = np.stack([v[:, :n] for v in x])
    x = (x - np.percentile(x, 99.9)) / 80 + 1            # one scale for all three: how loud they are to each other tells
    tab, fit, _ = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    opens = score.opens(main)
    notes = np.array([(a, max(b, a + .05), opens[m.string] + m.fret, m.string, m.fret)
                      for m, a, b in zip(main.notes, fit(np.array([m.start for m in main.notes])), fit(np.array([m.end for m in main.notes])))])
    np.savez(FOLDER / f"{song.id}.npz", x=x.clip(0, 1.2).astype(np.float16), notes=notes, step=HOP / separate.LOW_RATE, faster=pitch.speed(cents) if cents else 1.)
    return f"{song.id}: {x.shape}"


def _picture(song):
    if (FOLDER / f"{song.id}.npz").exists():
        return f"{song.id}: there"
    try:
        return picture(song)
    except Exception as e:
        return f"!! {song.id}: {e!r}"


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    a = ask.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    FOLDER.mkdir(exist_ok=True)
    wanted = {p.stem for p in HEARD.glob("*.npz")}
    with get_context("spawn").Pool(a.jobs) as pool:
        for line in pool.imap_unordered(_picture, [s for s in catalog.train_songs() if s.id in wanted]):
            if "!!" in line:
                print(line, flush=True)
    print(len(list(FOLDER.glob("*.npz"))), "songs")


if __name__ == "__main__":
    main()
