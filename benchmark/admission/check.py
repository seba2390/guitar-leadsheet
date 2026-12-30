"""Check songs against every rule, look for a better video where the recording is what fails, and write passes.csv.

    python -m benchmark admit            # every song without a valid pass
    python -m benchmark admit SONG ...   # these again

The tab is checked first: when it fails, no recording is looked for. When only the recording fails, up to MORE other
videos are tried by the same rules, and the best that passes them all takes its place. What was tried is in
data/videos-tried.csv, so that nobody looks at it twice."""
import csv
import multiprocessing
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .. import align, catalog, intake, recordings, tabs
from . import collection, limits, match, passes, recording, tab as of_tab

MORE = 6
TRIED = ["id", "url", "title", "seconds", "heard", "why"]


def hear(tab, song, video, audio, folder, separate=None):
    """The numbers of rules about the recording. `folder` keeps the separated guitar, or already has it."""
    if separate is None:
        from leadsheet.sound import separate
    main = tabs.main_guitar(tab)
    mix = separate.extract_audio(audio, folder / "mix.wav")
    if not (alone := next(folder.glob(f"stems/**/{separate.ALONE}"), None)):
        separate.separate(mix, folder / "stems", device="auto", cleaner=False)
        alone = next(folder.glob(f"stems/**/{separate.ALONE}"))
    whole, guitar = recording.levels(mix), recording.levels(alone)
    heard = align.audio_features(mix)
    fit = align.align(tab, None, heard=heard)
    fine, _ = align.refine(tab, mix, fit)
    spectrum, fps = match.spectrum(alone)
    right = match.notes_heard(main.notes, spectrum, fps, fine)
    playing = np.zeros(len(whole), bool)
    for n in main.notes:
        playing[max(int(fit(n.start) * 10), 0):max(int(fit(n.end) * 10) + 1, 0)] = True
    return {"other_version": len(recording.other_version(video, song)), "level": float(recording.guitar_level(whole, guitar, playing)),
            "length": match.length(tab, recording.sounding(whole)), "pitch": fit.lead,
            "jump": match.jump(tab, fit),
            "in_time": match.in_time(main.notes, right), "heard": float(right.mean())}


def better(song, tab, known, numbers, search, download, listen=hear, first=()):
    """(video, audio file, numbers) of the best other video that passes, or None, and what was tried. `known` were
    looked at already, `first` are tried before the search. The caller removes the folder the file is in."""
    best, tried, seen = None, [], {v["id"] for v in known}
    for query in (None, f"{song.artist} {song.title} official audio", f"{song.artist} {song.title} album version",
                  f"{song.artist} {song.title} remastered"):
        found = first if query is None else recordings.candidates(tab, song.title, song.artist, search(query))
        for v in sorted(found, key=lambda v: abs(v["duration"] - tab.duration)):  # the likeliest first
            if v["id"] in seen or len(tried) >= MORE:
                continue
            seen.add(v["id"])
            folder = Path(tempfile.mkdtemp(prefix="video-"))
            audio = download(v, folder)
            if audio is None:
                shutil.rmtree(folder)
                continue
            got = listen(tab, song, v, audio, folder)
            why = limits.broken({**numbers, **got})
            tried.append({"id": song.id, "url": f"https://www.youtube.com/watch?v={v['id']}", "title": v["title"],
                          "seconds": v["duration"], "heard": round(got["heard"], 3), "why": "; ".join(why)})
            if not why and (best is None or got["heard"] > best[2]["heard"]):
                if best:
                    shutil.rmtree(best[3])
                best = (v, audio, got, folder)
            else:
                shutil.rmtree(folder)
    return best, tried


def check(song, link, data=catalog.DATA, work=None, search=recordings.search, download=recordings.download, listen=hear):
    """(the song's row for passes.csv, its new link or None, the videos tried)."""
    file, audio = catalog.file_of(song.id, data), recordings.file_of(song.id, data)
    row = {"id": song.id, "measured_by": passes.measured_by()}
    if file is None:
        return row, None, []
    tab = tabs.read(file)
    row.update(tab=passes.fingerprint(file), **of_tab.measure(tab))
    if limits.broken(row, "tab"):
        return row, None, []
    video = {"id": link["url"].split("v=")[-1], "title": link["title"]} if link and link.get("url") else None
    if audio and video:
        with tempfile.TemporaryDirectory() as d:
            kept = work and work / song.id
            row.update(audio=passes.fingerprint(audio),
                       **listen(tab, song, video, audio, kept if kept and (kept / "mix.wav").exists() else Path(d)))
        if not limits.broken(row):
            return row, None, []
    lost = [{**video, "channel": link["channel"], "duration": float(link["seconds"] or 0)}] if video and not audio else []
    best, tried = better(song, tab, [video] if video and audio else [], row, search, download, listen, lost)
    if best is None:
        return row, None, tried
    v, found, numbers, folder = best
    if audio:
        (data / "replaced").mkdir(exist_ok=True)
        audio.replace(data / "replaced" / audio.name)
    new = data / f"{song.id}{found.suffix}"
    shutil.move(found, new)
    shutil.rmtree(folder)
    row.update(audio=passes.fingerprint(new), **numbers)
    return row, {**(link or {}), "id": song.id, "url": f"https://www.youtube.com/watch?v={v['id']}", "title": v["title"],
                 "channel": v["channel"], "seconds": round(v["duration"]), "confidence": "confirmed",
                 "why": "passes every rule"}, tried


def _job(job):
    song, link = job
    try:
        return song.id, check(song, link, work=catalog.DATA / "runs"), None
    except recordings.Blocked as e:
        return song.id, None, e
    except Exception as e:  # the network, a broken file: the song has no pass, and the reason is printed
        return song.id, None, f"{type(e).__name__}: {str(e)[:200]}"


def run(songs, jobs=6, say=print):
    """Check these songs, a few at a time, and keep every result as soon as it is there."""
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    rows, links, stop = passes.load(), recordings.links(), False
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for sid, got, error in pool.imap_unordered(_job, [(s, links.get(s.id)) for s in songs]):
            if isinstance(error, recordings.Blocked):
                stop = stop or say(f"{error}: songs that need another video wait until then", flush=True) or True
            if error:
                say(f"{sid}: ! not checked, {error}", flush=True)
                continue
            rows[sid], link, tried = got
            passes.save(rows)
            if link:
                if (heard := catalog.DATA / "runs" / sid).exists():  # what the engine heard in the video before
                    (catalog.DATA / "replaced").mkdir(exist_ok=True)
                    shutil.move(heard, catalog.DATA / "replaced" / f"{sid}-runs")
                links[sid] = link
                recordings.save_links(links)
            _note(tried)
            why = passes.why_not(sid, passes.load())
            say(f"{sid}: " + ("FAILS, " + "; ".join(why) if why else "passes" + (", with another video" if link else "")), flush=True)
    return rows


def _note(tried, data=catalog.DATA):
    file = data / "videos-tried.csv"
    new = not file.exists()
    with open(file, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, TRIED, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerows(tried)


def prune(songs, data=catalog.DATA, waiting=catalog.WAITING):
    """(the songs that have a valid pass, a line for each of the others). Those go to waiting.csv, what data/ has of
    them to data/not-admitted/, and their numbers in data/failed.csv. A better tab brings them back."""
    rows, kept, out, lines = passes.load(), [], [], []
    twins = collection.twins([s for s in songs if not passes.why_not(s.id, rows)], rows)
    for s in songs:
        why = passes.why_not(s.id, rows) or ([f"the same song as {twins[s.id]}"] if s.id in twins else [])
        if why:
            out.append(s)
            if catalog.file_of(s.id, data):
                intake.put_aside(s.id, data)
                lines.append(f"{s.id}: NOT ADMITTED, {'; '.join(why)}")
        else:
            kept.append(s)
    before = {s.id: s for s in (catalog.listed(waiting) if Path(waiting).exists() else [])}
    before.update((s.id, s) for s in out)
    catalog.save([s for i, s in sorted(before.items()) if i not in {k.id for k in kept}], waiting)
    return kept, lines
