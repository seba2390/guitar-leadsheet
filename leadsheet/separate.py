"""Audio extraction and source separation (Demucs: voice vs. everything else)."""
import subprocess
import sys
from pathlib import Path


def extract_audio(src: Path, dst: Path, sr: int = 44100) -> Path:
    """Decode any audio/video file to a stereo WAV with ffmpeg."""
    if not dst.exists():
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-ac", "2", "-ar", str(sr), str(dst)],
            check=True,
        )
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
