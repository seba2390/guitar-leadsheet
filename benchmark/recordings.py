"""Find the recording each tab was written from: try likely videos until one fits the tab's notes.

Results are in data/youtube.csv, the audio in data/<id>.m4a (or .webm). Both stay local."""
import csv
import re
import tempfile
import shutil
import unicodedata
from pathlib import Path

from . import catalog, tabs

COLUMNS = ["id", "url", "title", "channel", "seconds", "reference", "confidence", "official", "why"]
AUDIO = (".m4a", ".webm", ".opus", ".mp3", ".wav", ".flac")
OTHER = r"\b(live|cover|karaoke|lesson|tutorial|remix|sped up|slowed|reaction|backing track|playthrough)\b"
TRIES = 6


def _plain(text):
    text = unicodedata.normalize("NFKD", text or "")
    text = re.sub(r"['’`]", "", "".join(c for c in text if not unicodedata.combining(c)).lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def audio_of(sid, data=catalog.DATA):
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
    """The videos worth trying, likeliest first: named like the song, about as long as the tab, and
    not called live, a cover and so on unless the song is."""
    own, out = _plain(f"{title} {artist}"), []
    for k, v in enumerate(videos):
        text, words = _plain(f"{v['title']} {v['channel']}"), _plain(title).split()
        found = sum(w in text for w in words) / max(len(words), 1)
        by = [w for w in _plain(artist).split() if w not in ("the", "and")]
        named = sum(w in text.replace(" ", "") for w in by) / max(len(by), 1)
        if found < 0.7 or named < 0.5 or not 0.8 * tab.duration <= (v["duration"] or 0) <= 1.6 * tab.duration:
            continue
        other = set(re.findall(OTHER, text)) - set(re.findall(OTHER, own))
        out.append((bool(other), k, v))
    return [v for *_, v in sorted(out, key=lambda x: x[:2])]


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
    except yt_dlp.utils.DownloadError:
        return None
    return next(iter(Path(folder).glob(video["id"] + ".*")), None)


def find(song, row=None, data=catalog.DATA, search=search, download=download, align=None):
    """(the song's new row for youtube.csv, one line to print). Keeps the audio when it is right."""
    if align is None:
        from .align import align
    tab = tabs.read(data / f"{song.id}.gp")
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
    why = f"{len(tried)} recordings tried, none fits the tab" if tried else "no recording could be tried"
    return dict(row or {}, id=song.id, confidence="none", why=why), f"{song.id}: ! {why}"


def find_all(songs, data=catalog.DATA, say=print):
    rows = links(data)
    for s in songs:
        done = rows.get(s.id, {}).get("confidence") in ("confirmed", "none")
        if (data / f"{s.id}.gp").exists() and not done:
            rows[s.id], line = find(s, rows.get(s.id), data)
            save_links(rows, data)  # after each song, so that a stopped run goes on where it was
            say(line)
