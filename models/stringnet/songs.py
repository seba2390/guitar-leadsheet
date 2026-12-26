"""Clips of the train songs: the notes of the tab, cut out of the separated guitar, with the string the tab names.

python -m models.stringnet.songs songs [--only ID ...] [--jobs 4]     # writes data/songs.npz

First each song's guitar is separated as the engine does it and its tab is lined up with the recording (stems/, a few
minutes a song). Then only clear notes are kept: the song fits its tab, the note's own overtones rise where it starts, and
it is loud next to every pitch that nobody plays. No fret of a song gives more than a few clips."""
import argparse
import os
import pickle
import subprocess
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from benchmark import catalog, recordings
from . import clips, data

STEMS = data.FOLDER / "stems"
FITS, TIGHT = 0.5, 0.35      # how well a song must line up with its tab (align.py)
SHORTEST, HIGHEST = 0.1, 19  # seconds, fret
QUIETEST = -35               # dB, next to the whole guitar
PERIOD = 0.2                 # seconds from the attack in which another note counts as sounding with it
OFF = 30                     # cents from the song's usual tuning
ARRAYS = ("P", "M", "O", "near", "tuning")


def inside(spans, when, starts):
    """Reserve the attack search and the full overtone windows on both sides, in audio seconds."""
    starts = np.asarray(starts)
    return np.any([(starts >= when(a) + 0.25) & (starts < when(b) - 0.5) for a, b in spans], axis=0)


def prepare(song, threads=4):
    """The song's guitar by itself and when each moment of its tab is heard, kept in stems/."""
    import torch
    from benchmark import run
    from leadsheet.sound import separate
    torch.set_num_threads(threads)
    STEMS.mkdir(parents=True, exist_ok=True)
    sound, times = STEMS / f"{song.id}.flac", STEMS / f"{song.id}.pkl"
    if sound.exists() and times.exists():
        return
    with tempfile.TemporaryDirectory(dir=STEMS) as folder:
        mix, guitar = Path(folder) / "mix.wav", Path(folder) / "guitar.wav"
        separate.extract_audio(recordings.audio_of(song.id), mix)
        if not times.exists():
            _, fit, tight = run.lined_up(song.id)
            times.write_bytes(pickle.dumps({"tab": fit.tab, "audio": fit.audio, "score": fit.score, "tight": tight}))
        if not sound.exists():
            separate._only_guitar(mix, guitar, "cpu")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(guitar), "-ac", "1", str(sound)], check=True)


def of_note(sound, loud, start, end, midi, others, crowded=False, certain=False):
    """The clip of a note as a dict, or why it is not clear enough. `others`: the pitches that sound with it;
    `crowded`: some of them are another player's; `certain`: it is known to be there, so it only has to be heard at all."""
    alone = not others
    at, rise = clips.attack(sound, start, midi)
    if rise < (1 if certain else 4 if alone else 3):
        return "no attack"
    picture, envelope, known = clips.clip(sound, at, midi)
    if known["level"] < loud + QUIETEST:
        return "faint"
    clear = clips.clearness(sound, at, midi, others)
    if clear < 0.35 if certain else clear < (1 if alone or crowded else 0.85) or (alone and known["share"] < 0.45):
        return "not clear"
    return {"P": picture, "M": envelope, "O": clips.overlap(midi, others), "near": clips.neighbours(midi, others), "pitch": midi,
            "n": len(others) + 1, "t": at, "dur": end - start, "off": known["off"], "share": known["share"], "rise": rise, "rel": clear}


def cut(song):
    """(the song's id, its clips, how many notes were left out and why)"""
    import soundfile as sf
    why = {}

    def no(reason):
        why[reason] = why.get(reason, 0) + 1

    times = pickle.loads((STEMS / f"{song.id}.pkl").read_bytes())
    if times["score"] < FITS or times["tight"] < TIGHT:
        no("song doesn't line up")
        return song.id, [], why
    sound, rate = sf.read(STEMS / f"{song.id}.flac", dtype="float32")
    assert rate == clips.RATE
    loud = 20 * np.log10(np.sqrt(np.mean(sound ** 2)) + 1e-9)

    def heard(t):
        return float(np.interp(t, times["tab"], times["audio"]))

    tab = catalog.read_tab(song.id)
    guitars = [t for t in tab.tracks if any(t.tuning) and t.notes and "Chords" not in t.name and (t.program is None or 24 <= t.program <= 31)]
    notes = np.array([(heard(n.start), heard(n.end), n.midi, k, n.string, n.fret) for k, t in enumerate(guitars) for n in t.notes])
    out = []
    for k, track in enumerate(guitars):
        kept = {}
        if len(track.tuning) != 6:
            continue
        if tab.spans is not None:
            safe = inside(tab.spans, heard, [heard(n.start) for n in track.notes])
        for i, note in enumerate(track.notes):
            if tab.spans is not None and not safe[i]:
                no("passage edge")
                continue
            start, end, midi = heard(note.start), heard(note.end), note.midi
            if end - start < SHORTEST or not 0 <= note.fret <= HIGHEST:
                no("short")
                continue
            now = np.minimum(notes[:, 1], min(end, start + PERIOD)) - np.maximum(notes[:, 0], start - 0.03) > 0.03
            own, same = notes[:, 3] == k, notes[:, 2] == midi
            if (now & same & ((notes[:, 4] != note.string) | (notes[:, 5] != note.fret))).any():
                no("same pitch elsewhere too")
                continue
            others = sorted({int(p) for p in notes[now & ~same, 2]})
            crowded = len({int(p) for p in notes[now & ~own & ~same & ~np.isin(notes[:, 2], notes[now & own, 2]), 2]})
            place, most = (note.string, note.fret, len(others)), 30 if len(others) < 3 and not crowded else 12
            if len(others) >= data.MOST:
                no("too many at once")
            elif kept.get(place, 0) >= most:
                no("enough of it")
            else:
                got = of_note(sound, loud, start, end, midi, others, crowded)
                if isinstance(got, str):
                    no(got)
                    continue
                kept[place] = kept.get(place, 0) + 1
                out.append({**got, "string": note.string, "fret": note.fret, "capo": midi - note.fret - track.tuning[note.string],
                            "tuning": np.array(track.tuning), "program": track.program or -1, "track": k, "start": note.start})
    if out:
        usual = np.median([c["off"] for c in out])
        out = [c for c in out if abs(c["off"] - usual) <= OFF]
    return song.id, out, why


def save(path, rows):
    """`rows`: a dict a clip, all with the same keys"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.stack([r[k] for r in rows]) if k in ARRAYS else np.array([r[k] for r in rows]) for k in rows[0]})


def _ready(job):
    prepare(*job)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name", help="of the .npz to write: songs, or new for songs added later")
    ask.add_argument("--only", nargs="+", metavar="ID")
    ask.add_argument("--jobs", type=int, default=2, help="songs at once; separating one takes some 2 GB")
    a = ask.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    todo = [s for s in catalog.lessons() if (not a.only or s.id in a.only) and catalog.read_tab(s.id) and recordings.audio_of(s.id)]
    by = {s.id: s for s in todo}
    with Pool(a.jobs) as pool:
        pool.map(_ready, [(s,) for s in todo], chunksize=1)
        rows = []
        for sid, got, why in pool.imap(cut, todo):
            print(f"{sid:48s} {len(got):5d} clips; left out: {why}", flush=True)
            rows += [{"song": sid, "artist": by[sid].artist, **c} for c in got]
    if not rows:
        return print("no clips: none of these songs lines up with its tab")
    save(data.FOLDER / f"{a.name}.npz", rows)


if __name__ == "__main__":
    main()
