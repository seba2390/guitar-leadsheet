"""Audio extraction and source separation (Demucs: voice vs. everything else)."""
import re
import subprocess
import sys
import time
from pathlib import Path


def is_link(text: str) -> bool:
    return re.match(r"^https?://", text.strip()) is not None


def link_info(url: str, browser: str | None = None) -> dict:
    """Title and id of a YouTube / Instagram / ... link, without downloading."""
    return _ask(url, browser)[0]


def download(url: str, dest: Path, browser: str | None = None) -> Path:
    """Download a link's sound (best audio, else the whole video) into `dest`."""
    found = sorted(dest.glob("download.*"))
    if found:
        return found[0]
    save = {"outtmpl": str(dest / "download.%(ext)s")}
    path = _ask(url, browser, save)[1]
    if browser and not has_sound(path):  # Instagram, to visitors who are not signed in
        path.unlink()
        path = _ask(url, browser, save, signed_in=True)[1]
    return path


SIGN_IN = re.compile(r"cookies|sign(ed)?[ -]?in|log(ged)?[ -]?in|private", re.I)
TRY_AGAIN = re.compile(r"HTTP Error (403|429|5\d\d)|timed out|connection", re.I)


def _ask(url, browser, save=None, signed_in=False, tries=4):
    """What yt-dlp says about a link, and the file it saved if `save` is given.

    The browser's sign-in is read only for a site that asks for one: macOS wants the
    keychain password for it, and most links (YouTube) do without."""
    import yt_dlp

    opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True,
            "noprogress": True, "noplaylist": True, **(save or {})}
    if signed_in:
        opts["cookiesfrombrowser"] = (browser,)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=save is not None)
            return info, Path(ydl.prepare_filename(info)) if save else None
    except yt_dlp.utils.DownloadError as e:
        # YouTube turns down a download now and then, and gives it when asked anew
        again = tries > 1 and TRY_AGAIN.search(str(e))
        if not again and (signed_in or not browser or not SIGN_IN.search(str(e))):
            raise
    if again:
        time.sleep(5 - tries)
        return _ask(url, browser, save, signed_in, tries - 1)
    return _ask(url, browser, save, signed_in=True)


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
