"""Check the passages in which one guitar of several plays alone, and write passages.csv and supplement.csv.

    python -m benchmark passages             # every waiting song with several guitars whose files or rules changed
    python -m benchmark passages SONG ...    # these again

A song's files are in data/parts/: its tab, `.json`, `.guitars.json` (which passages the maintainer's annotation names) and recording.
What was heard in a recording is kept in data/heard/ (2 MB a song), so that a changed limit or rule takes seconds. At most
SPLITTING recordings are separated at once, and a recording's sound is thrown away once it was looked at."""
import hashlib
import inspect
import json
import multiprocessing
import os
import pickle
import shutil
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import align, catalog, recordings, tabs
from ..recordings import _plain
from . import collection, limits, match, parts, passages, passes, recording, second, tab as of_tab

FILES, HEARD = catalog.DATA / "parts", catalog.DATA / "heard"
SPLITTING = 3


def files(sid):
    """(tab, recording, annotation) of a waiting song, None for what isn't there."""
    guide = FILES / f"{sid}.guitars.json"
    return catalog.file_of(sid, FILES), recordings.file_of(sid, FILES), guide if guide.exists() else None


def who(artist):
    return _plain(artist).removeprefix("the ").strip()


def held_back(song, benchmark):
    """Why a song may not teach, whatever its passages are like, or None: no song of the benchmark teaches in another version.
    The split it was drawn for before it failed says nothing, and its artist may have songs in any split: `run.models` scores
    those with models that never heard the artist."""
    for s in benchmark:
        if collection._title(s) == collection._title(song) and (s.split != "train" or who(s.artist) == who(song.artist)):
            return f"it is a version of a {s.split} song"
    return None


def ears():
    """A fingerprint of the code that listens: what older code heard is listened to again."""
    return hashlib.sha256("".join(map(inspect.getsource, (align, recording.levels, match.spectrum, second.panned))).encode()).hexdigest()[:10]


def _split(sid):
    """Separate one recording, on the graphics card."""
    try:
        from leadsheet.sound import separate
        folder = Path(os.environ.get("TMPDIR", "/tmp")) / "passages" / sid
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        mix = separate.extract_audio(files(sid)[1], folder / "mix.wav")
        separate.separate(mix, folder / "stems", device="auto", cleaner=False)
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
        return sid, folder, None
    except Exception:
        return sid, None, traceback.format_exc()[-400:]


def _hear(job):
    sid, folder = job
    try:
        from leadsheet.sound import separate
        tab_file, audio, _ = files(sid)
        tab, mix, alone = tabs.read(tab_file), folder / "mix.wav", next(folder.glob(f"stems/**/{separate.ALONE}"))
        spectrum, fps = match.spectrum(alone)
        rough = align.align(tab, None, heard=align.audio_features(mix))
        fine, tight = align.refine(tab, mix, rough)
        keep = dict(tab=passes.fingerprint(tab_file), audio=passes.fingerprint(audio), ears=ears(),
                    whole=recording.levels(mix).astype(np.float32), guitar=recording.levels(alone).astype(np.float32),
                    spectrum=spectrum.astype(np.float16), pan=second.panned(alone), fps=fps, fit=fine, rough=rough, tight=tight)
        HEARD.mkdir(exist_ok=True)
        part = HEARD / f"{sid}.part"
        part.write_bytes(pickle.dumps(keep))
        part.replace(HEARD / f"{sid}.pkl")
        return sid, None
    except Exception:
        return sid, traceback.format_exc()[-400:]
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def heard(sid):
    """What was heard in the song's recording, or None when it, or the tab, is another file now."""
    file = HEARD / f"{sid}.pkl"
    if not file.exists():
        return None
    tab_file, audio, _ = files(sid)
    e = pickle.loads(file.read_bytes())
    if tab_file is None or audio is None or (e["tab"], e["audio"], e.get("ears")) != (passes.fingerprint(tab_file), passes.fingerprint(audio), ears()):
        return None
    return passages.Heard(*(e[k] for k in ("whole", "guitar", "spectrum", "pan", "fps", "fit", "rough", "tight")))


def judge(job):
    """The rows of passages.csv of one song."""
    song, title = job
    e, (tab_file, audio, guide) = heard(song.id), files(song.id)
    if e is None or guide is None:
        return []
    tab = tabs.read(tab_file)
    whole = {"other_version": len(recording.other_version({"title": title}, song)) if title else None, "length": match.length(tab, recording.sounding(e.whole)),
             "pitch": e.rough.lead, "jump": match.jump(tab, e.rough)}
    same = {"id": song.id, "tab": passes.fingerprint(tab_file), "audio": passes.fingerprint(audio), "guide": passes.fingerprint(guide),
            "measured_by": parts.measured_by(), **{f"song_{k}": v for k, v in whole.items()}}
    return [{**same, "track": p.track, "first": p.first, "last": p.last, "start": p.start, "end": p.end,
             "from": float(e.fit(p.start)), "to": float(e.fit(p.end)), **got}
            for p, got in passages.of_song(tab, e, json.loads(guide.read_text(encoding="utf-8")))]


def run(songs, benchmark, jobs=16, again=(), say=print):
    """Listen to what wasn't heard yet, judge every passage by today's rules and save. Gives the rows."""
    links, spawn = recordings.links(), multiprocessing.get_context("spawn")
    ready = [s for s in songs if all(files(s.id)) and len(of_tab.guitars(tabs.read(files(s.id)[0]))) > 1]
    todo = [s.id for s in ready if s.id in again or heard(s.id) is None]
    if todo:
        with spawn.Pool(SPLITTING) as gpu, spawn.Pool(jobs) as cpu:
            looking = []
            for sid, folder, error in gpu.imap_unordered(_split, todo):
                if error:
                    say(f"{sid}: ! not separated, {error}", flush=True)
                    continue
                looking.append(cpu.apply_async(_hear, ((sid, folder),)))
                while sum(not w.ready() for w in looking) > 3 * jobs:  # so much sound may wait at once
                    next(w for w in looking if not w.ready()).wait()
            for sid, error in (w.get() for w in looking):
                if error:
                    say(f"{sid}: ! not heard, {error}", flush=True)
    with spawn.Pool(jobs) as cpu:
        rows = sum(cpu.map(judge, [(s, links.get(s.id, {}).get("title", "")) for s in ready], chunksize=4), [])
    why = {s.id: held_back(s, benchmark) for s in ready}
    parts.save([r for r in rows if not why[r["id"]]])
    kept = {p.song for p in parts.parts().values()}
    catalog.save([replace(s, traits="file", split="train") for s in sorted(ready, key=lambda s: s.id) if s.id in kept], catalog.SUPPLEMENT)
    return rows, why
