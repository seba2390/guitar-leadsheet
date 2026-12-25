"""The raw spectrum of our train songs: a constant-Q transform, three lines to a semitone, of the guitar alone, of what is left
without voice, drums and bass, and of the bass; and when the tab's guitar plays what.

python -m models.tuningnet.spectra --jobs 30"""
import argparse
import os
from multiprocessing import get_context

import numpy as np

from benchmark import catalog, run, score, tabs
from leadsheet.guitar.tuningnet import HIGH, LOW, PER, STEP, spectrum  # noqa: F401 (PER for the others)
from leadsheet.sound import pitch, separate
from ..stringnet import data
from .songs import HEARD

FOLDER = data.FOLDER / "tuning-spectra"
LOWEST, HIGHEST = LOW, HIGH


def measured(song):
    import soundfile as sf
    from scipy.signal import resample_poly
    out = run.RUNS / song.id
    stem = out / "stems" / "htdemucs" / "mix"
    guitar, bass = sf.read(stem / separate.LOW, dtype="float32", always_2d=True)[0].T
    sound, rate = sf.read(stem / separate.ALONE, dtype="float32", always_2d=True)
    alone = resample_poly(sound.mean(1), separate.LOW_RATE, rate)
    cents = int((out / "cents.txt").read_text())
    cents = cents if abs(cents) >= pitch.MIN_CENTS else 0
    faster = pitch.speed(cents) if cents else 1.
    return spectrum((alone, guitar, bass), faster), faster


def picture(song):
    x, faster = measured(song)
    tab, fit, _ = run.lined_up(song.id)
    main = tabs.main_guitar(tab)
    opens = score.opens(main)
    notes = np.array([(a, max(b, a + .05), opens[m.string] + m.fret, m.string, m.fret)
                      for m, a, b in zip(main.notes, fit(np.array([m.start for m in main.notes])), fit(np.array([m.end for m in main.notes])))])
    np.savez(FOLDER / f"{song.id}.npz", x=x.astype(np.float16), notes=notes, step=STEP, faster=faster)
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
