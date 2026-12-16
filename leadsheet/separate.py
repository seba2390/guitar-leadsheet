"""Audio extraction and source separation (Demucs: voice vs. everything else)."""
import re
import subprocess
import sys
from pathlib import Path


def is_link(text: str) -> bool:
    return re.match(r"^https?://", text.strip()) is not None


def link_info(url: str, browser: str | None = None) -> dict:
    """Title and id of a YouTube / Instagram / ... link, without downloading."""
    import yt_dlp

    with yt_dlp.YoutubeDL(_ydl_opts(browser)) as ydl:
        return ydl.extract_info(url, download=False)


def download(url: str, dest: Path, browser: str | None = None) -> Path:
    """Download a link's sound (best audio, else the whole video) into `dest`."""
    import yt_dlp

    found = sorted(dest.glob("download.*"))
    if found:
        return found[0]
    opts = {**_ydl_opts(browser), "outtmpl": str(dest / "download.%(ext)s")}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info))


def _ydl_opts(browser):
    opts = {"format": "bestaudio/best", "quiet": True, "no_warnings": True,
            "noprogress": True, "noplaylist": True}
    if browser:
        opts["cookiesfrombrowser"] = (browser,)
    return opts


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
    """Split the mix into vocals and accompaniment (the guitar, for a solo performer).

    Two-stem mode is the cheapest Demucs configuration and is all we need here.
    """
    stem_dir = outdir / model / mix_wav.stem
    guitar, vocals = stem_dir / "no_vocals.wav", stem_dir / "vocals.wav"
    if not guitar.exists():
        subprocess.run(
            [sys.executable, "-m", "demucs", "-n", model, "--two-stems", "vocals",
             "-d", device, "-o", str(outdir), str(mix_wav)],
            check=True,
        )
    return {"guitar": guitar, "vocals": vocals}
