"""Run the engine on every song whose recording is confirmed, and score it against the tab.

    python -m benchmark.run --jobs 8                       # the train and validation songs, the usual settings
    python -m benchmark.run --set validation --tag try --opt w_lv=3
    python -m benchmark.run --set train --tag known --opt tuning=tab       # what if the tuning were known?
    python -m benchmark.run --set test --tag release       # for a release only

The networks' outputs are kept in data/runs/<id>, so a second run only decides again (--fresh: listen
again too). Results: data/results/<tag>.json, one entry per song. Nothing here is committed."""
import argparse
import json
import multiprocessing
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from models.common.folds import fold
from models.chords.train import unseen as unseen_chords
from models.fingering.train import unseen as unseen_fingering
from models.key.train import unseen as unseen_key
from models.notes.train import unseen as unseen_notes
from models.stringnet.found import unseen as unseen_sound
from models.tuning.train import unseen as unseen_tuning
from models.tuningnet.ways import unseen as unseen_ear
from models.voicing.train import unseen as unseen_voicing
from . import align, catalog, recordings, score, tabs
from .admission import parts, passages
from .scores import METRICS

RUNS, RESULTS = catalog.DATA / "runs", catalog.DATA / "results"


def folder(sid):
    """Where what was heard in a recording is kept: the guitars of one song share it."""
    return RUNS / parts.song_of(sid)


def taught(tab, when, times, duration=0.0):
    """Which of these seconds of the recording the tab may say something about: all of a whole song's, and of a part those
    within a single passage, with room for a note matched a tenth of a second away.
    `when`: the tab's Fit, on the clock of `times`. `duration`: length of each window on that clock."""
    t = np.asarray(times, float)
    if tab.spans is None:
        return (t >= when(0.0) - 0.1) & (t + duration <= when(tab.duration))
    room = passages.EDGE + 0.1
    return np.any([(t >= when(a) + room) & (t + duration < when(b) - room) for a, b in tab.spans] or [np.zeros(t.shape, bool)], axis=0)


def lined_up(sid):
    """(the tab, its Fit to the recording, how tight that is). Worked out once, by the whole tab, also for a part of it."""
    tab, saved = catalog.read_tab(sid), folder(sid) / "timing.npz"
    if saved.exists():
        z = np.load(saved)
        return tab, align.Fit(z["tab"], z["audio"], *map(float, z["rest"][:4])), float(z["rest"][4])
    audio, whole = recordings.audio_of(sid), tab
    if parts.is_part(sid):
        from .admission import isolated
        whole = tabs.read(isolated.files(parts.song_of(sid))[0])  # only to line it up; what it returns is the part
    fit, tight = align.refine(whole, audio, align.align(whole, audio))
    folder(sid).mkdir(parents=True, exist_ok=True)
    np.savez(saved, tab=fit.tab, audio=fit.audio, rest=[fit.pace, fit.match, fit.lead, fit.wobble, tight])
    return tab, fit, tight


separating = None  # how many may separate at once: more run out of graphics memory, and then it takes minutes


def heard_when(sid, fit):
    """`fit` on the engine's own clock: it plays a recording that is off concert pitch a little slower or faster,
    and what is caught inside of it (not what comes out) has those times. Only once the engine has heard the song."""
    from leadsheet.sound import pitch
    cents = int((folder(sid) / "cents.txt").read_text())
    return (lambda t: fit(t) * pitch.speed(cents)) if abs(cents) >= pitch.MIN_CENTS else fit


def _start(gate):
    global separating
    separating = gate


SAME = ("cents.txt", "feat_beatthis_final0.npz", "feat_downbeats.npz", "feat_chords.npz", "feat_lvchordia.npz",
        "feat_key.npz")  # what the networks hear in the whole recording, whichever way the guitar is separated


def analyze(sid, options):
    """What the app would make of the recording. With the option stems=<name>, of the guitar that is
    already in stems/<name>/mix, made by another separator."""
    from leadsheet import engine
    from leadsheet.sound import separate
    out, other = folder(sid), options.pop("stems", None)
    mix = separate.extract_audio(recordings.audio_of(sid), out / "mix.wav")
    if other:
        guitar, base, out = out / "stems" / other / "mix" / "guitar.wav", out, out / other
        for f in [f for name in SAME for f in base.glob(f"**/{name}") if f.relative_to(base).parts[0] != other]:
            to = out / f.relative_to(base)
            if not to.exists() and (len(f.relative_to(base).parts) == 1 or f.parent.name.startswith("retuned")):
                to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, to)
    else:
        with separating:
            guitar = separate.separate(mix, out / "stems", device="auto")["guitar"]
    return engine.analyze_audio(mix, guitar, out, sid, options, progress=lambda *_: None)


def unseen(artist):
    """The models of the five-fold checks that never saw this artist, as engine options."""
    return {"hand_model": unseen_fingering(artist), "key_weights": unseen_key(artist),
            "chord_model": unseen_chords(artist), "shape_model": unseen_voicing(artist),
            "tuning_model": unseen_tuning(artist), "note_model": unseen_notes(artist),
            "string_model": unseen_sound(artist), "tuning_ear": unseen_ear(artist)}


def models(song):
    """The models to score a song with, as engine options: the app's own, but for each that learned from the song the
    one of its five-fold check that never saw the artist. So it is for a validation or test song whose artist taught it by
    passages. A model from before there was a train split (catalog.learned) learned from the validation songs too; none ever
    learned from a test song."""
    from .admission.isolated import who
    learned, same = catalog.learned(), [s for s in catalog.supplement() if who(s.artist) == who(song.artist)]
    taught = {song.id, *(s.id for s in same)}
    if song.split == "train":
        return unseen(song.artist)
    return {k: m for k, m in unseen(same[0].artist if same else song.artist).items()
            if (k not in learned and song.split != "test") or taught & set(learned.get(k, ()))}


def known(tab):
    """The tab's own tuning and capo, as an engine option."""
    main = tabs.main_guitar(tab)
    return {"tuning": "standard", "capo": "0"} if main is None or len(main.tuning) != 6 else {"guitar": (score.opens(main), main.capo)}


def by_fold(options, artist):
    """Options whose file is one of five, `{fold}` in its name: the one that never saw this artist."""
    return {k: v.replace("{fold}", str(fold(artist))) for k, v in options.items()}


def one(job):
    song, options = job
    start = time.time()
    try:
        (RUNS / song.id).mkdir(parents=True, exist_ok=True)
        tab, fit, tight = lined_up(song.id)
        options = {**{k: str(m) for k, m in models(song).items()}, **by_fold(options, song.artist)}
        if options.get("tuning") == "tab":
            options = {**options, **known(tab)}
        result = score.view(analyze(song.id, dict(options)))
        got = score.score(song, tab, fit, tight, result)
        said = {k: result[k] for k in ("key", "bpm", "meter_label")}
        return song.id, {"scores": got, "said": said, "tight": tight, "seconds": time.time() - start}, None
    except Exception:
        return song.id, None, traceback.format_exc()


def listen(song):
    """Let the engine hear a song that teaches by passages, so that the models can learn from it. It is never scored."""
    start = time.time()
    try:
        folder(song.id).mkdir(parents=True, exist_ok=True)
        tight = lined_up(song.id)[2]
        analyze(song.id, {})
        return f"{parts.song_of(song.id)} {time.time() - start:.0f}s, tight {tight:.2f}"
    except Exception:
        return f"!! {song.id}\n{traceback.format_exc()}"


def average(rows, metric):
    v = [r["scores"][metric] for r in rows if metric in r["scores"]]
    return (100 * float(np.mean(v)), len(v)) if v else (None, 0)


def table(songs, results):
    """The scores of each set, as lines of text."""
    sets = {"all": songs, **{s: [x for x in songs if x.split == s] for s in catalog.SPLITS},
            **{m: [x for x in songs if x.meter_class == m] for m in catalog.METER_CLASSES}}
    sets = {k: [results[s.id] for s in v if s.id in results] for k, v in sets.items()}
    out = [f"{'':36s}" + "".join(f"{k:>15s}" for k in sets), f"{'songs':36s}" + "".join(f"{len(v):15d}" for v in sets.values())]
    for m, name in METRICS.items():
        cells = [average(v, m) for v in sets.values()]
        if cells[0][1]:
            out.append(f"{name:36s}" + "".join(f"{v:9.1f} ({n:3d})" if n else f"{'':15s}" for v, n in cells))
    return out


def record(tag, version):
    """Keep a run as the scores of a version: every song in results/<version>.json, the mean of the songs in progress.txt in scores.csv."""
    import datetime
    from . import scores
    songs = json.loads((RESULTS / f"{tag}.json").read_text())["songs"]
    same = scores.songs()
    if version.endswith("-candidate"):
        eligible = {s.id for s in catalog.load() if s.split in ("train", "validation")}
        if set(songs) != eligible or not all(row["scores"] for row in songs.values()):
            raise ValueError("The preview requires a complete train and validation run, without test songs")
    if missing := [i for i in same if i not in songs]:
        return print("not kept, these songs have no score:", *missing)
    kept = Path(__file__).resolve().parent / "results" / f"{version}.json"
    kept.parent.mkdir(exist_ok=True)
    lines = [f"{json.dumps(i)}: " + json.dumps({k: round(v, 4) for k, v in songs[i]["scores"].items()}) for i in sorted(songs)]
    kept.write_text("{\n" + ",\n".join(lines) + "\n}\n")
    today = datetime.date.today().isoformat()
    new = [scores.Score(today, version, m, round(v, 1)) for m in METRICS for v, n in [average([songs[i] for i in same], m)] if n]
    replaced = {version, f"{version}-candidate"}
    scores.save([x for x in scores.load() if x.version not in replaced] + new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--set", choices=catalog.SPLITS, help="train and validation when left out; test only when asked for")
    ap.add_argument("--only", default="", help="songs whose id has this in it, or a file of ids")
    ap.add_argument("--tag", default="last")
    ap.add_argument("--opt", action="append", default=[], help="engine option key=value; {fold} in it is the artist's")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--record", metavar="VERSION", help="don't run: keep the results of --tag as this version's scores")
    ap.add_argument("--passages", action="store_true", help="don't score: hear the songs of supplement.csv, for the models to learn from")
    a = ap.parse_args()
    if a.passages:
        songs, spawn = {parts.song_of(s.id): s for s in catalog.supplement()}, multiprocessing.get_context("spawn")
        with spawn.Pool(a.jobs, _start, (spawn.Semaphore(3),)) as pool:
            for line in pool.imap_unordered(listen, songs.values()):
                print(line, flush=True)
        return
    if a.record:
        return record(a.tag, a.record)
    rows, listed = recordings.links(), Path(a.only).read_text().split() if a.only and Path(a.only).is_file() else None
    wanted = lambda sid: sid in listed if listed is not None else a.only in sid
    songs = [s for s in catalog.load() if s.split in ([a.set] if a.set else ["train", "validation"]) and wanted(s.id)
             and rows.get(s.id, {}).get("confidence") == "confirmed" and s.traits == "file" and recordings.audio_of(s.id)]
    if any(not m.exists() for s in songs for m in models(s).values()):
        return print("first run python -m models.notes.train, then models.fingering, .chords, "
                     ".key, .tuning and .voicing: "
                     "a song that models learned from is scored with ones that never saw its artist")
    options = {**dict(o.split("=", 1) for o in a.opt), **({"fresh": "1"} if a.fresh else {})}
    results, start = {}, time.time()
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(a.jobs, _start, (spawn.Semaphore(3),)) as pool:
        for sid, got, error in pool.imap_unordered(one, [(s, options) for s in songs]):
            if error:
                print(f"!! {sid}\n{error}", flush=True)
            else:
                results[sid] = got
                print(f"{len(results)}/{len(songs)} {sid} {got['seconds']:.0f}s", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps({"options": options, "songs": results}, indent=1))
    print("\n".join(table(songs, results)), f"\n{time.time() - start:.0f} seconds")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
