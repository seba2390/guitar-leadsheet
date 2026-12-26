"""Recheck immutable inputs and the real, mixture and held-out prediction joins."""
import argparse

import numpy as np

from benchmark import catalog, recordings, run, score
from leadsheet.notes import notechooser as chooser
from leadsheet.sound import features, pitch, separate
from models.common.folds import fold
from models.stringnet import made
from . import audio, mixtures
from .replay import ROOT


def verify(song, modes):
    sub, mix, alone, wide, cents = audio.paths(song)
    folder = run.folder(song.id)
    tab, _, tight = run.lined_up(song.id)
    if not tab or len(run.models(song)) != 8:
        raise ValueError("Missing tab or fold")
    files = [audio.__file__, chooser.__file__, features.__file__, pitch.__file__, score.__file__,
             catalog.tab_of(song.id), recordings.audio_of(song.id), folder / "timing.npz",
             folder / "cents.txt", mix, alone, wide,
             *(sub / ("feat_" + name + ".npz") for name in ("guitarnet", "dettato_maps", "alone_guitarnet", "alone_dettato"))]
    token = audio.key(song, files)
    name = song.id + ".npz"
    with np.load(ROOT / "real" / name) as z:
        if z["token"] != token or int(z["fold"]) != fold(song.artist):
            raise ValueError("Changed source, features, recording, tab or clock")
        for mode in modes:
            with np.load(ROOT / mode / name) as pred:
                if any(not np.array_equal(pred[k], z[k]) for k in ("token", "t", "p", "fold")):
                    raise ValueError("Changed prediction inputs")
    if tight >= score.TIGHT:
        with np.load(ROOT / "mix" / name) as z:
            code = audio.key(song, [mixtures.__file__, made.__file__, separate.__file__])
            if z["parent"] != token or z["token"] != code or int(z["fold"]) != fold(song.artist):
                raise ValueError("Changed mixture or source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*")
    args = parser.parse_args()
    for song in audio.roster():
        verify(song, args.modes)
    print("Checked sources, clocks, folds, mixtures and", len(args.modes), "prediction sets")
