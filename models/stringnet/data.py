"""The clips the network learns from, and how often each is drawn.

They lie in models/stringnet/data/ (local, never committed: they are cut from recordings), one .npz for each source:
  songs.npz      the clear notes of the train songs, with the string the tab names      (songs.py)
  new.npz        the same of songs added later, so that earlier runs stay comparable
  guitarset.npz  GuitarSet, clean acoustic guitar with a pickup on each string           (guitarset.py)
  made.npz       notes made from the physics of strings                                  (made.py)
  band.npz       practice songs: known strings in a real band, taken out of the mix again (band.py)
In each, one row a note: P picture, M envelope, O overlap, near (clips.py), pitch, string (0 = low E), n (notes at once), the
open strings (`tuning` or `open`), and of the songs artist, song, program, fret and capo."""
from pathlib import Path

import numpy as np
import torch

from benchmark import catalog
from benchmark.admission import limits
from ..common.folds import FOLDS, fold

FOLDER = Path(__file__).with_name("data")
MOST = 6           # notes at once
OFTENEST = 10.0    # how many times more often `even` may draw a clip
KINDS = {24: "nylon", 25: "steel", 26: "clean", 27: "clean", 28: "clean", 29: "overdriven", 30: "distorted"}


def kind(program):
    return np.array([KINDS.get(int(p), "other") for p in program])


def load(name, folder=FOLDER):
    """(what the network sees of each note, the rest that is known of it)"""
    with np.load(folder / f"{name}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    if folder == FOLDER and name not in limits.OUTSIDE:  # cut from our songs: only from those that have passed
        catalog.demand({str(s) for s in d["song"]}, f"{name}.npz")
        artists = {s.id: s.artist for s in catalog.lessons()}
        if len(d["song"]) != len(d["pitch"]) or len(d["artist"]) != len(d["pitch"]) or any(
                artists.get(s) != a for s, a in zip(d["song"], d["artist"])):
            raise ValueError(f"{name}.npz: every clip needs the current train ID and artist")
    keep = d["n"] <= MOST if name == "guitarset" else np.ones(len(d["pitch"]), bool)
    d = {k: v[keep] if len(v) == len(keep) else v for k, v in d.items()}
    opens = d.get("tuning", d.get("open"))
    opens = np.array([40, 45, 50, 55, 59, 64]) if opens is None else opens
    fret = d["pitch"][:, None] - opens
    if "capo" in d:
        fret = np.where(fret < d["capo"][:, None], -12, fret)  # a string can't be played below the capo
    notes = {k: torch.from_numpy(d[k]) for k in ("P", "M", "O", "near")}
    notes.update(midi=torch.from_numpy(d["pitch"]).long(), fret=torch.from_numpy(fret).long(), string=torch.from_numpy(d["string"]).long())
    return notes, {k: v for k, v in d.items() if k not in ("P", "M", "O", "near")}


def fair(d, rows):
    """How often each clip of the songs is drawn: no artist, string, sound or number of notes drowns the others."""
    weight = np.ones(len(rows))
    of_song = np.char.add(d["song"][rows].astype(str), d["string"][rows].astype(str))
    for key, much in ((of_song, 0.5), (d["string"][rows], 0.5), (d["artist"][rows], 0.4), (kind(d["program"][rows]), 0.3), (d["n"][rows], 0.3)):
        _, which, count = np.unique(key, return_inverse=True, return_counts=True)
        weight *= (1 / count[which]) ** much
    return weight / weight.sum()


def even(weight, pitch, string):
    """The weights, each pitch's share spread evenly over the strings it is played on, so that the pitch alone says nothing
    about the string. No clip is drawn more than OFTENEST times as often as before."""
    cell = np.asarray(pitch) * 8 + np.asarray(string)
    cells, which = np.unique(cell, return_inverse=True)
    now = np.bincount(which, weight)
    pitches = cells // 8
    want = np.array([now[pitches == p].sum() / ((pitches == p) & (now > 0)).sum() for p in pitches])
    new = weight * np.minimum(want / np.maximum(now, 1e-12), OFTENEST)[which]
    return new * weight.sum() / new.sum()


class Mixture:
    """All sources of a run in one: `notes`, and the weights to draw them with when a fold's artists are left out."""

    def __init__(self, shares, evenly=False, folder=FOLDER):
        """`shares`: {source: its part of the draws}; the songs always come first"""
        self.shares, self.evenly = shares, evenly
        loaded = {name: load(name, folder) for name in ("songs", *(s for s in shares if s != "songs"))}
        self.songs = loaded["songs"][1]
        self.at, first = {}, 0
        for name, (notes, _) in loaded.items():
            self.at[name] = np.arange(first, first + len(notes["midi"]))
            first += len(notes["midi"])
        self.known = {name: d for name, (_, d) in loaded.items()}
        self.notes = {k: torch.cat([notes[k] for notes, _ in loaded.values()]) for k in loaded["songs"][0]}
        self.size = first

    def heard_later(self, k):
        """The rows of `songs` whose artists fold `k` leaves out: the ones to test on."""
        return np.flatnonzero(np.array([fold(a) for a in self.songs["artist"]]) == k)

    def weights(self, k):
        out = np.zeros(self.size)
        for name, share in self.shares.items():
            rows, d = self.at[name], self.known[name]
            if not share:
                continue
            if "artist" in d:
                rows = rows[np.array([fold(a) for a in d["artist"]]) != k]
                w = fair(d, rows - self.at[name][0])
            elif name.startswith("band"):
                if k < 0 or "back_fold" not in d:
                    raise ValueError("Practice songs need five folds and a backing per song. Run band pack first.")
                rows = rows[d["back_fold"] != k]
                _, which, count = np.unique(d["song"][rows - self.at[name][0]], return_inverse=True, return_counts=True)
                w = 1 / np.sqrt(count[which])
            else:
                w = np.ones(len(rows))
            if not len(rows):
                raise ValueError(f"No {name} clips left without fold {k}")
            w = w / w.sum() * share
            local = rows - self.at[name][0]
            out[rows] = even(w, d["pitch"][local], d["string"][local]) if self.evenly else w
        return out / out.sum()


__all__ = ["FOLDS", "FOLDER", "Mixture", "even", "fair", "fold", "kind", "load"]
