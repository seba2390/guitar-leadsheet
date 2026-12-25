"""Practice songs whose every string is certain, and that sound as our songs do.

A passage of a SynthTab tab is played on a guitar whose strings we know, through a random amplifier and room, often with a
second guitar, over the band of a train song without its guitar. Then the engine's own separator takes the guitar out of that
mix again, and the clips are cut as songs.py cuts them, but less clear ones too, as their strings are certain. The guitar is one of
  techs      Guitar-TECHS (zenodo.org/records/14963133, CC BY 4.0): two electric guitars, every string and fret recorded alone,
             open and muted with the palm
  scales, chords, bends   what the same two players play themselves, all over the neck: every string has a track of its own.
             Half of it straight from the guitar, half through their own amplifier
  music      twelve pieces by a third player of Guitar-TECHS
  made       notes made from the physics of strings (made.py)
  guitarset  GuitarSet's players, whole pieces

python -m models.stringnet.band backs --part 0 8         # the bands without guitar, some 3 minutes of one thread each
python -m models.stringnet.band songs 0 240 --part 0 8   # practice songs 0 to 239, as long each
python -m models.stringnet.band pack                     # writes data/band.npz

It needs data/techs/ (all of Guitar-TECHS, unpacked: P1_chords and so on, each with audio/ and midi/),
guitarset/ (guitarset.py) and synthtab.npz:
every six-string guitar in standard tuning of SynthTab, as t, pitch, string and `at`, where each guitar starts."""
import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

from benchmark import catalog, recordings
from . import clips, data, made, songs

FOLDER = data.FOLDER / "band"
RATE, SECONDS, OPEN = clips.RATE, 90, made.STANDARD
GUITARS = {"techs": 0.2, "scales": 0.13, "chords": 0.25, "music": 0.08, "bends": 0.06, "made": 0.18, "guitarset": 0.1}
PLAYED = ("scales", "chords", "music", "bends")
BAND = ("drums", "bass", "vocals", "piano")
FROM = (40, 135, 230)  # seconds into a song, where a band is taken from
SAME = 5  # clips of one place on the neck in a song


def separator(threads, gpu=False):
    """A function that keeps the named sources of a mix (2 x samples), with the engine's six-source model."""
    import torch
    from leadsheet.sound import separate
    torch.set_num_threads(threads)
    (net,), _ = separate._separator("htdemucs_6s")
    where = "cuda" if gpu else "cpu"
    net = net.to(where)

    def keep(mix, names):
        y = torch.from_numpy(mix.astype(np.float32))
        middle, spread = y.mean(0).mean(), y.mean(0).std() + 1e-8
        wanted = torch.tensor([[float(s in names) for s in net.sources]])
        return (separate._overlapped(net, (y - middle) / spread, wanted, where, 4 if gpu else 1)[0] * spread).numpy()
    return keep


def back(song, keep, since):
    """A minute and a half of the song's band without the guitar, from second `since` on."""
    import soundfile as sf
    path = FOLDER / "backs" / (f"{song.id}.flac" if since == FROM[0] else f"{song.id}.{since}.flac")
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=FOLDER) as folder:
        cut = Path(folder) / "cut.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(since), "-t", str(SECONDS + 2), "-i", str(recordings.audio_of(song.id)),
                        "-ac", "2", "-ar", str(RATE), str(cut)], check=True)
        y, _ = sf.read(cut, dtype="float32", always_2d=True)
    if len(y) >= 60 * RATE:
        band = keep(y.T, BAND)
        sf.write(path, band.T / max(1, np.abs(band).max()), RATE)


def techs_file(player, part, name, how="directinput"):
    """(sound, [(second, string, fret, pitch, end)]) of a recording of Guitar-TECHS, the notes moved to where they are heard.
    `how`: directinput, straight from the guitar, or micamp, a real amplifier with a microphone in front."""
    import mido
    import soundfile as sf
    folder = data.FOLDER / "techs" / f"{player}_{part}"
    sound, rate = sf.read(folder / f"audio/{how}/{how}_{name}.wav", dtype="float32", always_2d=True)
    f = Fraction(RATE, rate)
    sound = resample_poly(sound[:, np.abs(sound).max(0).argmax()], f.numerator, f.denominator).astype(np.float32)
    midi, notes = mido.MidiFile(folder / f"midi/midi_{name}.mid"), []
    tempo = next((m.tempo for t in midi.tracks for m in t if m.type == "set_tempo"), 500000)
    for track in midi.tracks:
        if track.name not in list("EADGBe"):  # a scale's own track, such as F
            continue
        string, ticks, on = "EADGBe".index(track.name), 0, {}
        for message in track:
            ticks += message.time
            now = mido.tick2second(ticks, midi.ticks_per_beat, tempo)
            if message.type == "note_on" and message.velocity > 0:
                on[message.note] = now
            elif message.type in ("note_on", "note_off") and message.note in on:
                since, fret = on.pop(message.note), message.note - OPEN[string]
                at, rise = clips.attack(sound, since, message.note, 0.15)
                if rise > 6 and 0 <= fret <= 22:
                    notes.append((at, string, int(fret), message.note, max(now, at + 0.1)))
    return sound, sorted(notes)


class Techs:
    """One player's electric guitar: a recording of every string and fret, some of them muted with the palm in some songs."""

    def __init__(self, player):
        self.acoustic, self.muted, self.takes = False, 0.0, []
        for part, name in (("singlenotes", "allsinglenotes"), ("techniques", "PalmMute")):
            sound, notes = techs_file(player, part, name)
            of = {}
            for at, string, fret, *_ in notes:
                x = sound[max(int((at - 0.004) * RATE), 0):int((at + 3.4) * RATE)].copy()
                of.setdefault((string, fret), x / (np.sqrt(np.mean(x[:6000] ** 2)) + 1e-9))
            self.takes.append(of)

    def note(self, string, fret, rng):
        whole, muted = (of.get((string, fret)) for of in self.takes)
        return muted if muted is not None and rng.random() < self.muted else whole


class Made:
    """A made-up guitar in standard tuning, usually electric; two takes of each note."""

    def __init__(self, rng):
        while True:
            self.guitar = made.guitar(rng, standard=True)
            self.acoustic, self.takes = self.guitar["kind"] != "electric", {}
            if not self.acoustic or rng.random() > 0.75:
                break

    def note(self, string, fret, rng):
        takes = self.takes.setdefault((string, fret), [])
        if len(takes) < 2:
            takes.append(made.note(self.guitar, string, fret, int(1.7 * RATE), 0, rng)[0].astype(np.float32))
        return takes[rng.integers(len(takes))]


def passage(tabs, rng):
    """(starts, strings, frets) of a minute and a half of a tab. The highest up the neck of a few is taken, as most tabs
    stay low, and one without open strings is often moved along the neck."""
    best, most = None, -1
    for _ in range(int(rng.choice([2, 8, 20]))):
        while True:
            k = int(rng.integers(len(tabs["at"]) - 1))
            a, b = tabs["at"][k], tabs["at"][k + 1]
            i = int(rng.integers(a, max(a + 1, b - 120)))
            j = i + np.searchsorted(tabs["t"][i:b], tabs["t"][i] + SECONDS - 3)
            if 60 < j - i < 1400:
                break
        start, string = tabs["t"][i:j] - tabs["t"][i], tabs["string"][i:j].astype(int)
        fret = tabs["pitch"][i:j].astype(int) - OPEN[string]
        if rng.random() < 0.35 and (fret == 0).mean() < 0.05:
            keep = fret > 0
            start, string, fret = start[keep], string[keep], fret[keep]
            fret = fret + int(rng.integers(1 - fret.min(), max(1, 20 - fret.max())))
        high = (fret >= 8).mean()
        if high > most:
            best, most = (start, string, fret), high
    return best


def play(guitar, start, string, fret, rng):
    """(sound, a row a note: start, end, pitch, string, fret). A string stops when it is played again."""
    size = SECONDS * RATE
    out, rows = np.zeros(size + 4 * RATE, np.float32), []
    uneven, ringing = rng.uniform(0, 3), rng.random() < 0.4
    for i, t in enumerate(start):
        again = np.flatnonzero((string[i + 1:] == string[i]) & (start[i + 1:] > t + 0.02))
        end = start[i + 1 + again[0]] if len(again) else t + 2.5
        later = start[start > t + 0.04]
        if not ringing and len(later):
            end = min(end, max(later[0] + rng.uniform(-0.01, 0.05), t + 0.09))
        x = guitar.note(int(string[i]), int(fret[i]), rng)
        if x is None:
            continue
        a = int((t + 0.5 + rng.normal(0, 0.004)) * RATE)
        n = min(int((end - t) * RATE), len(x), size - a)
        if n < int(0.07 * RATE):
            continue
        stop, last = np.ones(n, np.float32), min(int(0.012 * RATE), n)
        stop[-last:] = np.linspace(1, 0, last)
        out[a:a + n] += x[:n] * stop * 10 ** (rng.normal(0, uneven) / 20)
        rows.append((a / RATE, (a + n) / RATE, OPEN[string[i]] + fret[i], string[i], fret[i]))
    return out[:size], np.array(rows)


def pieces(rng):
    """The same of GuitarSet: a few pieces of one player."""
    import soundfile as sf
    folders = sorted((data.FOLDER / "guitarset").iterdir())
    player = folders[rng.integers(len(folders))].name[:2]
    folders = [f for f in folders if f.name[:2] == player]
    out, rows = np.zeros(0, np.float32), []
    while len(out) < 0.8 * SECONDS * RATE:
        folder = folders[rng.integers(len(folders))]
        x, _ = sf.read(folder / "audio.wav", dtype="float32", always_2d=True)
        since = len(out) / RATE
        rows += [(n["start"] + since, n["end"] + since, n["pitch"], n["string"], n["fret"]) for n in json.loads((folder / "truth.json").read_text())["notes"]]
        out = np.r_[out, x.mean(1)]
    return whole(out, rows)


def recorded(kind, rng):
    """A minute and a half of what the players of Guitar-TECHS play themselves, and whether a real amplifier is in it already:
    scales over the whole neck, chords, music, or bends and vibrato. Harmonics are left out, as they don't sound as their fret."""
    part = "techniques" if kind == "bends" else kind
    folders = [f for f in sorted((data.FOLDER / "techs").glob(f"P?_{part}")) if kind in PLAYED]
    player, how = folders[rng.integers(len(folders))], str(rng.choice(["directinput", "micamp"]))
    names = sorted(f.stem[5:] for f in (player / "midi").glob("*.mid") if kind != "bends" or f.stem[5:] in ("Bendings", "Vibrato"))
    out, rows = np.zeros(0, np.float32), []
    while len(out) < 0.8 * SECONDS * RATE:  # the pieces of music are short
        sound, notes = techs_file(player.name[:2], part, names[rng.integers(len(names))], how)
        sound = sound / (np.sqrt(np.mean(sound ** 2)) + 1e-9)
        first, since = rng.uniform(0, max(0.0, len(sound) / RATE - SECONDS)), len(out) / RATE
        for i, (at, string, fret, midi, end) in enumerate(notes):
            after = [n[0] for n in notes[i + 1:i + 9] if kind == "scales" or n[1] == string]  # a string stops when it is played again
            end = min([end, at + 2.5, *after[:1]]) if kind != "scales" else min([at + 2.5, *after[:1]])
            if at > first and end - at > 0.05:
                rows.append((at - first + since, end - first + since, midi, string, fret))
        out = np.r_[out, sound[int(first * RATE):int((first + SECONDS) * RATE)]]
    return *whole(out, rows), how == "micamp"


def whole(sound, rows):
    """Made as long as every practice song."""
    sound = np.r_[sound, np.zeros(max(0, SECONDS * RATE - len(sound)), np.float32)][:SECONDS * RATE]
    return sound / (np.sqrt(np.mean(sound ** 2)) + 1e-9), np.array([r for r in rows if r[1] < SECONDS - 0.3])


def amplified(y, clean, rng):
    """Through an amplifier, unless `clean` (an acoustic guitar, or a real amplifier has been there), a microphone and a room."""
    y = y / (np.quantile(np.abs(y[::20]), 0.97) + 1e-9)
    if not clean:
        drive = int(rng.choice(4, p=[0.35, 0.25, 0.2, 0.2]))
        gain = [0, rng.uniform(0.3, 1.2), rng.uniform(1.5, 6), rng.uniform(6, 40)][drive]
        if drive:
            y = lfilter(*butter(1, [rng.uniform(60, 250), rng.uniform(2500, 9000)], "band", fs=RATE), y) * 0.6 + y * 0.4
            y = np.tanh(gain * y + rng.uniform(0, 0.25) * (drive > 1)) / np.tanh(gain)
            y = y - y.mean()
        y = lfilter(*butter(3 if drive > 1 else 1, rng.uniform(3300, 7000) if drive > 1 else rng.uniform(5000, 14000), "low", fs=RATE), y)
    size = 2048
    tone = np.interp(np.log(np.linspace(40, RATE / 2, size // 2 + 1)), np.linspace(np.log(40), np.log(RATE / 2), 12), rng.normal(0, 4, 12))
    y = fftconvolve(y, np.fft.fftshift(np.fft.irfft(10 ** (tone / 20))) * np.hanning(size), "same")
    if rng.random() < 0.65:
        n = int(RATE * rng.uniform(0.1, 0.6))
        room = rng.normal(0, 1, n) * np.exp(-np.arange(n) / n * 6)
        room *= rng.uniform(0.05, 0.4) / np.sqrt((room ** 2).sum())
        room[0] += 1
        y = fftconvolve(y, room)[:len(y)]
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-9)).astype(np.float32)


def practice(seed, tabs, techs, keep):
    """Makes one practice song and cuts its clips."""
    import soundfile as sf
    path = FOLDER / "songs" / f"{seed}.npz"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rng, began = np.random.default_rng([77, seed]), time.time()

    def guitar(kind):
        if kind == "guitarset":
            y, rows = pieces(rng)
            return amplified(y, True, rng), rows
        if kind in PLAYED:
            y, rows, amp = recorded(kind, rng)
            return amplified(y, amp, rng), rows
        one = techs[rng.integers(len(techs))] if kind == "techs" else Made(rng)
        one.muted = rng.uniform(0, 1) if rng.random() < 0.35 else 0.0
        y, rows = play(one, *passage(tabs, rng), rng)
        return amplified(y, one.acoustic, rng), rows

    kind = str(rng.choice(list(GUITARS), p=list(GUITARS.values())))
    sound, notes = guitar(kind)
    sounds, notes = [sound], [np.c_[notes, np.zeros(len(notes))]]
    up = int(rng.choice([-4, -3, -2, -1, 0, 1, 2], p=[0.06, 0.08, 0.12, 0.17, 0.37, 0.12, 0.08]))
    if rng.random() < 0.35:
        sound, rows = guitar(str(rng.choice(["techs", "made"])))
        sounds.append(sound * 10 ** (rng.uniform(-12, -2) / 20))
        notes.append(np.c_[rows, np.ones(len(rows))])
    notes, faster = np.concatenate(notes), 1.0
    if up:  # played faster or slower, so tuned higher or lower
        f = Fraction(2 ** (-up / 12)).limit_denominator(120)
        sounds, faster = [resample_poly(s, f.numerator, f.denominator).astype(np.float32) for s in sounds], f.denominator / f.numerator
    notes[:, :2] /= faster
    notes[:, 2] += up

    backs = sorted((FOLDER / "backs").glob("*.flac"))
    name = backs[rng.integers(len(backs))]
    band = sf.read(name, dtype="float32", always_2d=True)[0][:min(len(sounds[0]), SECONDS * RATE)].T
    n, played = band.shape[1], 0
    for s in sounds:
        pan = rng.uniform(-0.5, 0.5) * (rng.random() < 0.6)
        played = played + np.stack([s[:n] * np.sqrt(0.5 - pan / 2), s[:n] * np.sqrt(0.5 + pan / 2)])
    level = rng.uniform(-10, 4)  # dB, the guitars against the band
    played *= (np.sqrt(np.mean(band ** 2)) + 1e-3) / (np.sqrt(np.mean(played ** 2)) + 1e-9) * 10 ** (level / 20)
    mix = band + played
    sound = keep(mix / max(1, np.abs(mix).max() / 0.98), ("guitar",)).mean(0)

    loud, seen, out = 20 * np.log10(np.sqrt(np.mean(sound ** 2)) + 1e-9), {}, []
    notes = notes[notes[:, 1] < n / RATE - 0.4]
    own = notes[:, 5] == 0
    for i in np.flatnonzero(own):
        start, end, midi, string, fret = notes[i, 0], notes[i, 1], *(int(x) for x in notes[i, 2:5])
        if end - start < 0.09 or fret > songs.HIGHEST:
            continue
        now = np.minimum(notes[:, 1], min(end, start + songs.PERIOD)) - np.maximum(notes[:, 0], start - 0.03) > 0.03
        same = notes[:, 2] == midi
        if (now & same & (notes[:, 3] != string)).any():
            continue
        others = sorted({int(p) for p in notes[now & ~same, 2]})
        crowded = bool((now & ~own & ~same & ~np.isin(notes[:, 2], notes[now & own, 2])).any())
        place = (string, fret, len(others))
        if len(others) >= data.MOST or seen.get(place, 0) >= SAME:
            continue
        got = songs.of_note(sound, loud, start, end, midi, others, crowded, certain=True)
        if not isinstance(got, str):
            seen[place] = seen.get(place, 0) + 1
            out.append({**got, "string": string, "fret": fret, "tuning": OPEN + up, "song": seed, "kind": kind,
                        "back": name.stem})
    if out:
        songs.save(path, out)
    print(f"{seed} {kind}: {len(out)} clips of {own.sum()} notes, {sum(c['fret'] >= 10 for c in out)} at fret 10 or higher, "
          f"{level:.0f} dB against {name.stem}, {time.time() - began:.0f} s", flush=True)


def backings(logs):
    """Recover the backing of older practice songs from the generator's output."""
    names = {}
    for path in logs:
        for line in path.read_text().splitlines():
            match = re.match(r"^(\d+) \w+: .* dB against (.+), \d+ s$", line)
            if match:
                seed, name = int(match[1]), match[2]
                if names.setdefault(seed, name) != name:
                    raise ValueError(f"Different backings for practice song {seed}")
    return names


def pack(which=None, logs=()):
    names = backings(logs)
    artists = {s.id: s.artist for s in catalog.train_songs()}
    parts = []
    for f in sorted((FOLDER / "songs").glob("*.npz")):
        seed = int(f.stem)
        if which and seed not in range(*which):
            continue
        with np.load(f) as z:
            part = {k: z[k] for k in z.files}
        name = part.pop("back")[0] if "back" in part else names.get(seed)
        song = re.sub(r"\.(135|230)$", "", name or "")
        if song not in artists:
            raise ValueError(f"Missing train backing for practice song {seed}. Supply its generator log with --logs.")
        part["back_fold"] = np.full(len(part["song"]), data.fold(artists[song]), np.int8)
        parts.append(part)
    if not parts:
        raise ValueError("No practice songs to pack")
    np.savez(data.FOLDER / "band.npz", **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
    fret = np.concatenate([p["fret"] for p in parts])
    print(f"{len(parts)} songs, {len(fret)} clips, {100 * (fret >= 10).mean():.0f}% at fret 10 or higher")


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=["backs", "songs", "pack"])
    ask.add_argument("which", type=int, nargs="*", help="the first practice song, and the one after the last")
    ask.add_argument("--logs", type=Path, nargs="+", default=[], help="generator logs for practice songs saved without backing names")
    ask.add_argument("--part", type=int, nargs=2, default=[0, 1], metavar=("I", "N"), help="every Nth, to run several at once")
    ask.add_argument("--threads", type=int, default=1)
    ask.add_argument("--gpu", action="store_true", help="separate on the graphics card (CUDA)")
    a = ask.parse_args()
    if a.which and len(a.which) != 2:
        ask.error("give both ends of the practice song range")
    if not a.gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    part, parts = a.part
    if a.what == "pack":
        return pack(a.which, a.logs)
    keep = separator(a.threads, a.gpu)
    if a.what == "backs":
        for s in catalog.train_songs():
            if zlib.crc32(s.id.encode()) % parts == part and recordings.audio_of(s.id):
                for since in FROM:
                    back(s, keep, since)
        return
    with np.load(data.FOLDER / "synthtab.npz") as z:
        tabs = {k: z[k] for k in ("t", "pitch", "string", "at")}
    techs = [Techs("P1"), Techs("P2")]
    for seed in range(*(a.which or [0, 240])):
        if seed % parts == part:
            practice(seed, tabs, techs, keep)


if __name__ == "__main__":
    main()
