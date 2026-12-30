"""Audio extraction and source separation (Demucs: voice vs. everything else)."""
import copy
import os
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from ..device import add_apart, best_device, roomy

LOW, LOW_RATE = "low.wav", 4410  # the guitar without voice, drums and bass, and the bass, for what lies low (`low_end`)
ALONE = "alone.wav"               # what the six-source model takes for the guitar (`alone`)
CLEAN = "clean.wav"               # the same, heard in what Stem Fission leaves without voice, drums and bass (`clean`)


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


def separate(mix_wav: Path, outdir: Path, device: str = "cpu", model: str = "htdemucs", cleaner: bool = True) -> dict:
    """Isolate the guitar. Two-stem Demucs: for the 4-source models the voice is split
    off and everything else is "guitar" (right for a solo performer); the six-source
    model (htdemucs_6s) has a guitar source of its own, for band recordings. Beside it go LOW, for `low_end`, and ALONE:
    that model's guitar has gaps, but tells the guitar's notes from the piano's and the strings'. And with `cleaner`, on a graphics
    card, CLEAN, in which the guitar's notes are told from the others' a little better."""
    stem_dir = outdir / model / mix_wav.stem
    six = model.endswith("_6s")
    stem = "guitar" if six else "vocals"
    keep = stem_dir / ("guitar.wav" if six else "no_vocals.wav")
    if device == "auto":
        device = best_device()
    elif device == "mps":
        add_apart()
    if not (keep.exists() and (stem_dir / LOW).exists()):
        _somewhere(device, lambda device: _demucs(mix_wav, stem_dir, model, stem, device))
    if not (six or (stem_dir / ALONE).exists()):
        try:
            _somewhere(device, lambda device: _only_guitar(mix_wav, stem_dir / ALONE, device))
        except Exception as e:  # its model can't be downloaded now, say: the notes are a little worse without
            print(f"the tab does without the guitar by itself: {e!r}", flush=True)
    if cleaner and roomy(device) and (stem_dir / ALONE).exists() and not (stem_dir / CLEAN).exists():
        try:  # never on the processor, where it takes longer than all the rest together
            _clean_guitar(mix_wav, stem_dir / CLEAN, device)
        except Exception as e:
            print(f"the notes do without Stem Fission: {e!r}", flush=True)
        finally:
            if device == "mps":  # the networks that come next need what it held
                import torch
                from . import fission
                fission.networks.cache_clear()
                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
    return {"guitar": keep, "vocals": stem_dir / "vocals.wav"}


def _somewhere(device, run):
    """Runs it on the device, or on the processor when that fails: MPS and CUDA have hiccups."""
    try:
        run(device)
    except Exception:
        if device == "cpu":
            raise
        run("cpu")


def low_end(guitar: Path):
    """(the guitar without voice, drums and bass, the bass), at LOW_RATE; None if this isn't a separated guitar."""
    import soundfile as sf
    path = Path(guitar).with_name(LOW)
    return tuple(sf.read(str(path), dtype="float32", always_2d=True)[0].T) if path.exists() else None


def alone(guitar: Path):
    """The guitar as the six-source model hears it; None if this isn't a separated guitar."""
    guitar = Path(guitar)
    path = guitar if guitar.name == "guitar.wav" else guitar.with_name(ALONE)
    return path if path.exists() else None


def clean(guitar: Path):
    """The guitar as the six-source model hears it after Stem Fission; None where there is none."""
    path = Path(guitar).with_name(CLEAN)
    return path if path.exists() else None


def _stay_on_the_card():
    """On Metal, Demucs 4.1 takes every stretch back to the processor for its Fourier transforms, as PyTorch had none
    for Metal once, and makes the same table of positions anew each time. The same sums, where the sound already is."""
    import torch
    from demucs import htdemucs, transformer

    def forth(x, n_fft=512, hop_length=None, pad=0):
        z = torch.stft(x.reshape(-1, x.shape[-1]), n_fft * (1 + pad), hop_length or n_fft // 4, n_fft,
                       torch.hann_window(n_fft, device=x.device), normalized=True, return_complex=True)
        return z.view(*x.shape[:-1], *z.shape[1:])

    def back(z, hop_length=None, length=None, pad=0):
        n_fft = 2 * z.shape[-2] - 2
        n = n_fft // (1 + pad)
        x = torch.istft(z.reshape(-1, *z.shape[-2:]), n_fft, hop_length, n, torch.hann_window(n, device=z.device),
                        normalized=True, length=length)
        return x.view(*z.shape[:-2], -1)

    htdemucs.spectro, htdemucs.ispectro = forth, back
    if not hasattr(transformer.create_2d_sin_embedding, "cache_info"):
        transformer.create_2d_sin_embedding = lru_cache(maxsize=4)(transformer.create_2d_sin_embedding)


@lru_cache(maxsize=2)
def _separator(model):
    """Demucs' networks (htdemucs_ft is four) and what each of them counts for each source."""
    import torch
    from demucs.pretrained import get_model

    _stay_on_the_card()

    bag = get_model(model)
    counts = torch.tensor(bag.weights, dtype=torch.float32)
    return [net.eval() for net in bag.models], counts / counts.sum(0)


def _demucs(mix_wav, into, model, stem, device):
    """What `python -m demucs --two-stems` writes: `stem` and the sum of the others, and LOW. The model stays loaded
    from song to song, and a graphics card gets several stretches of the song at once."""
    import soundfile as sf
    import torch
    from demucs.audio import save_audio
    from scipy.signal import resample_poly

    nets, counts = _separator(model)
    sources = nets[0].sources
    y, middle, spread = _evened(mix_wav)
    only = lambda name: torch.tensor([float(x == name) for x in sources])
    this, played = only(stem), only("guitar" if "guitar" in sources else "other")
    parts = sum(_overlapped(net.to(device), y, torch.stack([this * n, (1 - this) * n, played * n, only("bass") * n]), device,
                            {"cuda": 8, "mps": 2}.get(device, 1)) for net, n in zip(nets, counts))
    into.mkdir(parents=True, exist_ok=True)
    for name, sound, many in ((stem, parts[0], 1), (f"no_{stem}", parts[1], len(sources) - 1)):
        part = into / f"{name}.part.wav"
        save_audio(sound * spread + many * middle, part, samplerate=nets[0].samplerate)
        part.replace(into / f"{name}.wav")
    low = resample_poly((parts[2:].mean(1) * spread).numpy(), 1, nets[0].samplerate // LOW_RATE, axis=1)
    sf.write(str(into / f"{LOW}.part"), low.T, LOW_RATE, format="WAV", subtype="FLOAT")
    (into / f"{LOW}.part").replace(into / LOW)


def _evened(mix_wav):
    """(the recording as Demucs wants it, and what was taken off and divided by)"""
    import soundfile as sf
    import torch

    y = torch.from_numpy(sf.read(str(mix_wav), dtype="float32", always_2d=True)[0].T)
    middle, spread = y.mean(0).mean(), y.mean(0).std() + 1e-8
    return (y - middle) / spread, middle, spread


def _only_guitar(mix_wav, path, device):
    """Writes the guitar of the six-source model."""
    import torch
    from demucs.audio import save_audio

    (net,), _ = _separator("htdemucs_6s")
    y, middle, spread = _evened(mix_wav)
    this = torch.tensor([[float(x == "guitar") for x in net.sources]])
    sound = _overlapped(net.to(device), y, this, device, {"cuda": 8, "mps": 2}.get(device, 1))[0]
    part = path.with_suffix(".part.wav")
    save_audio(sound * spread + middle, part, samplerate=net.samplerate)
    part.replace(path)


def _clean_guitar(mix_wav, path, device):
    """Writes the six-source model's guitar of what Stem Fission leaves without voice, drums and bass."""
    import soundfile as sf
    import torch

    from . import fission

    y = torch.from_numpy(sf.read(str(mix_wav), dtype="float32", always_2d=True)[0].T)
    rest = fission.separate(y, device)[fission.SOURCES.index("other")]
    if not torch.isfinite(rest).all():
        raise RuntimeError(f"no sound came out on {device}")
    if device != "cuda":  # a laptop needs the memory for what comes next
        fission.networks.cache_clear()
    between = path.with_suffix(".rest.wav")  # in floats, as it may be louder than 1
    try:
        sf.write(str(between), rest.numpy().T, fission.RATE, subtype="FLOAT")
        _only_guitar(between, path, device)
    finally:
        between.unlink(missing_ok=True)


def _overlapped(net, y, parts, device, together):
    """demucs.apply.apply_model: stretches that overlap by a quarter, each counting less towards its ends. Demucs also
    moves the song by a random part of half a second; here it is always a quarter, so a song always sounds the same.
    parts: how much of each source goes into each of the sounds asked for."""
    import torch

    size, moved = int(net.segment * net.samplerate), net.samplerate // 4
    length = y.shape[1] + moved
    y = torch.nn.functional.pad(y, (size + moved, 2 * size))
    weight = torch.minimum(torch.arange(1, size + 1), torch.arange(size, 0, -1)).to(device) / (size // 2)
    parts = parts.to(device)
    out, total = torch.zeros(len(parts), len(y), length, device=device), torch.zeros(length, device=device)
    starts = range(0, length, int(0.75 * size))
    with torch.no_grad():
        for i in range(0, len(starts), together):
            some = [(s, min(size, length - s)) for s in starts[i:i + together]]
            before = [(size - n) // 2 for _, n in some]  # the last ones, too short, are heard with what is around them
            heard = net(torch.stack([y[:, size + s - b:2 * size + s - b] for (s, _), b in zip(some, before)]).to(device))
            for (s, n), b, x in zip(some, before, heard):
                out[..., s:s + n] += torch.einsum("ps,sct->pct", parts, x[..., b:b + n]) * weight[:n]
                total[s:s + n] += weight[:n]
    return (out / total)[..., moved:].cpu()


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
