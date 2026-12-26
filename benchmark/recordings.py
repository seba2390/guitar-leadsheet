"""Find the recording each tab was written from: try likely videos until one fits the tab's notes.

Results are in data/youtube.csv, the audio in data/<id>.m4a (or .webm). Both stay local."""
import csv
import re
import tempfile
import shutil
import unicodedata
from pathlib import Path

from . import catalog, tabs
from .admission import parts, passes

COLUMNS = ["id", "url", "title", "channel", "seconds", "reference", "confidence", "official", "why"]
AUDIO = (".m4a", ".webm", ".opus", ".mp3", ".wav", ".flac")
OTHER = r"\b(live|concert|session|acoustic|unplugged|demo|alternate|cover|karaoke|lesson|tutorial|remix|sped up|slowed|reaction|backing track|playthrough)\b"
TRIES = 6


def _plain(text):
    text = unicodedata.normalize("NFKD", text or "")
    text = re.sub(r"['’`]", "", "".join(c for c in text if not unicodedata.combining(c)).lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def audio_of(sid, data=catalog.DATA):
    """The recording of a song that has passed, or None when it isn't here. Of a part it is the whole recording, so that what
    listens has the music around a passage; what is learned from is for `tab.spans` to say (run.taught)."""
    if parts.is_part(sid):
        file = file_of(parts.song_of(sid), data / "parts")
        return parts.same_file(sid, file, "audio") if file else None
    file = file_of(sid, data)
    return passes.same_file(sid, file, "audio") if file and data is catalog.DATA else file


def file_of(sid, data=catalog.DATA):
    """The song's recording, whether it has passed or not: for finding and checking recordings only."""
    return next((data / f"{sid}{e}" for e in AUDIO if (data / f"{sid}{e}").exists()), None)


def links(data=catalog.DATA):
    f = data / "youtube.csv"
    if not f.exists():
        return {}
    with open(f, newline="", encoding="utf-8") as h:
        return {r["id"]: r for r in csv.DictReader(h)}


def save_links(rows, data=catalog.DATA):
    with open(data / "youtube.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, COLUMNS, restval="", extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows.values())


def candidates(tab, title, artist, videos):
    """The videos worth trying, in the order found: named like the song, about as long as the tab, and
    not called live, a cover and so on unless the tab is: those follow the same chords, but not in time."""
    own, out = _plain(f"{title} {artist} {tab.title} {tab.album}"), []
    for v in videos:
        text, words = _plain(f"{v['title']} {v['channel']}"), _plain(title).split()
        found = sum(w in text for w in words) / max(len(words), 1)
        by = [w for w in _plain(artist).split() if w not in ("the", "and")]
        named = sum(w in text.replace(" ", "") for w in by) / max(len(by), 1)
        if found < 0.7 or named < 0.5 or not 0.8 * tab.duration <= (v["duration"] or 0) <= 1.6 * tab.duration:
            continue
        if not set(re.findall(OTHER, text)) - set(re.findall(OTHER, own)):
            out.append(v)
    return out


class Blocked(Exception):
    """YouTube wants to know whether we are a person. Then we stop, and try again another day."""


def search(query, n=10):
    import yt_dlp
    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True}) as y:
        found = y.extract_info(f"ytsearch{n}:{query}", download=False)["entries"]
    return [{"id": v["id"], "title": v.get("title") or "", "channel": v.get("channel") or "",
             "duration": v.get("duration")} for v in found]


def download(video, folder):
    """The audio file, or None when YouTube doesn't give it."""
    import yt_dlp
    options = {"quiet": True, "no_warnings": True, "noprogress": True, "format": "bestaudio[ext=m4a]/bestaudio",
               "outtmpl": str(Path(folder) / "%(id)s.%(ext)s"), "max_filesize": 60_000_000}
    try:
        with yt_dlp.YoutubeDL(options) as y:
            y.download([f"https://www.youtube.com/watch?v={video['id']}"])
    except yt_dlp.utils.DownloadError as e:
        if "not a bot" in str(e):
            raise Blocked("YouTube asks for a sign-in; stopped, try again later") from None
        return None
    return next(iter(Path(folder).glob(video["id"] + ".*")), None)


def find(song, row=None, data=catalog.DATA, search=search, download=download, align=None):
    """(the song's new row for youtube.csv, one line to print). Keeps the audio when it is right."""
    if align is None:
        from .align import align
    if row and row.get("confidence") == "given" and (audio := audio_of(song.id, data)):
        fit = align(tabs.read(catalog.tab_of(song.id, data)), audio)
        if not fit.sure:
            return row, f"{song.id}: ! supplied recording does not fit the tab, score {fit.score:.1f}"
        confirmed = dict(row, confidence="confirmed", why=f"fits the tab, score {fit.score:.1f}")
        return confirmed, f"{song.id}: confirmed supplied recording, score {fit.score:.1f}"
    tab = tabs.read(catalog.file_of(song.id, data))
    artist = tab.artist if song.artist.startswith("Misc") and tab.artist else song.artist
    videos = []
    if row and row.get("url"):
        videos.append({"id": row["url"].split("v=")[-1], "title": row["title"], "channel": row["channel"],
                       "duration": float(row["seconds"] or 0)})
    seen, tried = set(), []
    for query in (None, f"{artist} {song.title} official audio", f"{artist} {song.title} album version"):
        for v in candidates(tab, song.title, artist, videos if query is None else search(query)):
            if v["id"] in seen or len(tried) >= TRIES:
                continue
            seen.add(v["id"])
            with tempfile.TemporaryDirectory() as d:
                audio = download(v, d)
                if audio is None:
                    continue
                try:
                    fit = align(tab, audio)
                except ValueError:
                    continue
                tried.append(fit.score)
                if fit.sure:
                    shutil.move(audio, data / f"{song.id}{audio.suffix}")
                    new = dict(row or {}, id=song.id, url=f"https://www.youtube.com/watch?v={v['id']}", title=v["title"],
                               channel=v["channel"], seconds=round(v["duration"]), confidence="confirmed",
                               why=f"fits the tab, score {fit.score:.1f}")
                    return new, f"{song.id}: confirmed, score {fit.score:.1f}: {v['title']} ({v['channel']})"
    if seen and not tried:  # YouTube gave none of them: that says nothing about the song, so look again next time
        return row, f"{song.id}: ! no recording could be tried"
    why = f"{len(tried)} recordings tried, none fits the tab" if tried else "no recording looks like it"
    return dict(row or {}, id=song.id, confidence="none", why=why), f"{song.id}: ! {why}"


def _find(job):
    song, row, data = job
    try:
        return song.id, *find(song, row, data)
    except Blocked as e:
        return song.id, None, e
    except Exception as e:  # the network, a video that is gone: tried again next time
        return song.id, row, f"{song.id}: ! {type(e).__name__}: {str(e)[:100]}"


def find_all(songs, data=catalog.DATA, say=print, jobs=4):
    """Every song that has its tab and wasn't looked for yet, a few at a time."""
    import multiprocessing
    rows = links(data)
    todo = [(s, rows.get(s.id), data) for s in songs if catalog.file_of(s.id, data)
            and rows.get(s.id, {}).get("confidence") not in ("confirmed", "none")]
    with multiprocessing.get_context("spawn").Pool(jobs) as pool:
        for sid, row, line in pool.imap_unordered(_find, todo):
            if isinstance(line, Blocked):
                say(line, flush=True)
                break  # leaving the pool stops the others
            if row:
                rows[sid] = row
                save_links(rows, data)  # after each song, so that a stopped run goes on where it was
            say(line, flush=True)


def fetch(data=catalog.DATA, say=print, jobs=3):
    """Get the confirmed recordings this machine doesn't have, from the links already found."""
    from concurrent.futures import ThreadPoolExecutor
    want = [r for r in links(data).values() if r["confidence"] == "confirmed" and not file_of(r["id"], data)]

    def get(row):
        with tempfile.TemporaryDirectory() as d:
            audio = download({"id": row["url"].split("v=")[-1]}, d)
            if audio:
                shutil.move(audio, data / f"{row['id']}{audio.suffix}")
        return bool(audio) or say(f"{row['id']}: ! YouTube doesn't give it", flush=True)

    got, pool = 0, ThreadPoolExecutor(jobs)
    try:
        for ok in pool.map(get, want):
            got += bool(ok)
    except Blocked as e:
        say(e, flush=True)
    pool.shutdown(cancel_futures=True)
    say(f"{got} of {len(want)} missing recordings fetched", flush=True)
