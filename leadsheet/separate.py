"""Audio extraction and source separation (Demucs: voice vs. everything else)."""
import copy
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def is_link(text: str) -> bool:
    return re.match(r"^https?://", text.strip()) is not None


def link_info(url: str, sign_in: "SignIn | None" = None) -> dict:
    """Title and id of a YouTube / Instagram / ... link, without downloading."""
    return _ask(url, sign_in or SignIn())[0]


def download(url: str, dest: Path, sign_in: "SignIn | None" = None) -> Path:
    """Download a link's sound (best audio, else the whole video) into `dest`."""
    found = sorted(dest.glob("download.*"))
    if found:
        return found[0]
    return _ask(url, sign_in or SignIn(), {"outtmpl": str(dest / "download.%(ext)s")})[1]


ASKS_SIGN_IN = re.compile(r"cookies|sign(ed)?[ -]?in|log(ged)?[ -]?in|private", re.I)
TRY_AGAIN = re.compile(r"HTTP Error (403|429|5\d\d)|timed out|connection", re.I)
KEPT_SITES = ("youtube.com", "instagram.com")


class SignIn:
    """The sign-in links may use: that of `browser`, and a copy of it in the file `keep`.

    macOS wants the keychain password when a browser's cookies are read. So that happens only
    when a site asks for a sign-in (most links do without), at most once a song, and with
    `keep` only when the copy there no longer works. The copy holds only KEPT_SITES' cookies,
    and only its owner can read it."""

    def __init__(self, browser: str | None = None, keep: Path | None = None):
        self.browser = browser
        self.keep = keep if browser else None
        self.cookies = self._load()
        self.browser_read = False

    def ways(self):
        """The cookies to ask a site with, one try after the other."""
        yield []
        if self.cookies:
            yield self.cookies
        if self.browser and not self.browser_read:
            import yt_dlp

            self.browser_read = True
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True,
                                   "cookiesfrombrowser": (self.browser,)}) as ydl:
                self.cookies = list(ydl.cookiejar)
            yield self.cookies

    def worked(self, cookies):
        """A site took these cookies (and may have renewed some): use them from now on."""
        self.cookies = list(cookies)
        kept = [copy.copy(c) for c in self.cookies if _of_kept_site(c.domain)]
        if not self.keep or not kept:
            return
        from yt_dlp.cookies import YoutubeDLCookieJar

        jar = YoutubeDLCookieJar()
        for c in kept:
            jar.set_cookie(c)
        part = self.keep.with_name(self.keep.name + ".part")
        try:
            self.keep.parent.mkdir(parents=True, exist_ok=True)
            part.unlink(missing_ok=True)
            os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            jar.save(str(part))
            os.replace(part, self.keep)
        except OSError as e:  # the song matters more than the copy
            part.unlink(missing_ok=True)
            print(f"couldn't remember the sign-in: {e}", file=sys.stderr)

    def _load(self):
        if not self.keep or not self.keep.exists():
            return []
        from yt_dlp.cookies import YoutubeDLCookieJar

        try:
            jar = YoutubeDLCookieJar(str(self.keep))
            jar.load()
        except (OSError, ValueError):  # LoadError is an OSError
            return []
        return [c for c in jar if _of_kept_site(c.domain)]


def _of_kept_site(domain: str) -> bool:
    return any(("." + domain.lstrip(".")).endswith("." + site) for site in KEPT_SITES)


def _ask(url, sign_in, save=None):
    """What yt-dlp says about a link, and the file it saved if `save` is given. Signs in only
    for a site that asks for it, or that gives a video without its sound (Instagram)."""
    import yt_dlp

    answer = refused = None
    for cookies in sign_in.ways():
        if answer:  # without sound: once more, signed in
            answer[1].unlink()
            answer = None
        try:
            info, path, after = _fetch(url, cookies, save)
        except yt_dlp.utils.DownloadError as e:
            if not ASKS_SIGN_IN.search(str(e)):
                raise
            refused = e
            continue
        answer = info, path
        if path is None or has_sound(path):
            if cookies:
                sign_in.worked(after)
            break
    if not answer:
        raise refused
    return answer


def _fetch(url, cookies, save, tries=4):
    """yt-dlp's answer with these cookies, the file it saved, and the cookies afterwards."""
    import yt_dlp

    opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True,
            "noprogress": True, "noplaylist": True, **(save or {})}
    while True:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                for c in cookies:
                    ydl.cookiejar.set_cookie(copy.copy(c))
                info = ydl.extract_info(url, download=save is not None)
                path = Path(ydl.prepare_filename(info)) if save else None
                return info, path, list(ydl.cookiejar) if cookies else []
        except yt_dlp.utils.DownloadError as e:
            # YouTube turns down a download now and then, and gives it when asked anew
            tries -= 1
            if not tries or not TRY_AGAIN.search(str(e)):
                raise
        time.sleep(4 - tries)


def has_sound(path: Path) -> bool:
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                          "stream=index", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return res.returncode != 0 or bool(res.stdout.strip())


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "song"


def extract_audio(src: Path, dst: Path, sr: int = 44100) -> Path:
    """Decode any audio/video file to a stereo WAV with ffmpeg."""
    if not dst.exists():
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vn", "-ac", "2", "-ar", str(sr), str(dst)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            if "does not contain any stream" in res.stderr or "matches no streams" in res.stderr:
                raise SystemExit("This recording has no sound. Instagram often sends video without "
                                 "sound unless you are signed in: pick your browser in Settings.")
            raise SystemExit(res.stderr.strip()[-2000:])
    return dst


def separate(mix_wav: Path, outdir: Path, device: str = "cpu", model: str = "htdemucs") -> dict:
    """Isolate the guitar. Two-stem Demucs: for the 4-source models the voice is split
    off and everything else is "guitar" (right for a solo performer); the six-source
    model (htdemucs_6s) has a guitar source of its own, for band recordings."""
    stem_dir = outdir / model / mix_wav.stem
    six = model.endswith("_6s")
    stem = "guitar" if six else "vocals"
    keep = stem_dir / ("guitar.wav" if six else "no_vocals.wav")
    if not keep.exists():
        if device == "auto":
            device = _best_device()
        res = subprocess.run(
            [sys.executable, "-m", "demucs", "-n", model, "--two-stems", stem,
             "-d", device, "-o", str(outdir), str(mix_wav)],
            capture_output=True, text=True,
        )
        if res.returncode != 0 and device != "cpu":
            # MPS / CUDA hiccups: CPU always works
            return separate(mix_wav, outdir, "cpu", model)
        if res.returncode != 0:
            raise RuntimeError(res.stderr[-3000:])
    return {"guitar": keep, "vocals": stem_dir / "vocals.wav"}


def _best_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def song_names(text, info=None):
    """(title, artist) from a link's own data, or from a name like "Artist - Song
    (Official Video)"; the artist is "" when nothing says who it is."""
    info = info or {}
    if info.get("track") and info.get("artist"):
        return info["track"], info["artist"]
    clean = re.sub(r"\s*[(\[][^)\]]*\b(official|video|audio|lyrics?|visuali[sz]er|hd|hq|4k|remaster(ed)?)\b[^)\]]*[)\]]",
                   "", text, flags=re.I).strip() or text
    parts = re.split(r"\s+[-\u2013\u2014]\s+", clean, maxsplit=1)
    if len(parts) == 2 and all(parts):
        return parts[1], parts[0]
    return clean, info.get("artist") or ""
