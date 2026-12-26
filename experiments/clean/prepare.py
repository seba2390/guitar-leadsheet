"""Rebuild the training inputs in a fresh workspace after the benchmark run.

python -m experiments.clean.prepare PATH_TO_SYNTHTAB_PICKLE
Only cached benchmark stems made from the checked files in this run may be used.
"""
import argparse
import pickle
import subprocess
from pathlib import Path

import numpy as np

from benchmark import catalog, recordings, run
from leadsheet.guitar.tuning import STANDARD
from leadsheet.sound.separate import ALONE
from models.common import synthtab
from models.stringnet import data, songs


def prepare_stems():
    songs.STEMS.mkdir(parents=True)
    for song in catalog.lessons():
        sid = song.id
        if not recordings.audio_of(sid):
            raise FileNotFoundError(sid)
        _, fit, tight = run.lined_up(sid)
        source = run.folder(sid) / "stems" / "htdemucs" / "mix" / ALONE
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source), "-ac", "1",
                        str(songs.STEMS / f"{sid}.flac")], check=True)
        with (songs.STEMS / f"{sid}.pkl").open("xb") as f:
            pickle.dump(dict(tab=fit.tab, audio=fit.audio, score=fit.score, tight=tight), f)


def outside(name, titles):
    parts = name.split(" - ")
    if len(parts) < 2 or synthtab.is_listed(name, titles):
        return False
    text = synthtab.plain(name)
    versions = [synthtab.plain(part) for part in parts[1:]]
    return not any((len(t) > 4 and t in text) or text.endswith(t) or any(v.startswith(t) for v in versions)
                   for t in titles)


def prepare_tabs(source):
    # Recheck the archive against today's list, even if it was filtered on import.
    titles = synthtab.on_our_list()
    with source.open("rb") as f:
        archive = pickle.load(f)
    keep = [s for s in archive if outside(s[0], titles)]
    print(f"SynthTab: {len(keep)} kept, {len(archive) - len(keep)} excluded", flush=True)
    with synthtab.FILE.open("xb") as f:
        pickle.dump(keep, f, protocol=4)
    data.FOLDER.mkdir(parents=True, exist_ok=True)
    (data.FOLDER / "synthtab.pkl").symlink_to(synthtab.FILE.resolve())
    guitars = [g for _, tracks, _ in keep for g, by, opens in tracks if tuple(opens) == STANDARD and by == 0]
    rows = np.concatenate(guitars)
    np.savez(data.FOLDER / "synthtab.npz", t=rows[:, 0], pitch=rows[:, 2].astype(int),
             string=rows[:, 1].astype(int), at=np.cumsum([0] + list(map(len, guitars[:-1]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    prepare_stems()
    prepare_tabs(args.archive)
