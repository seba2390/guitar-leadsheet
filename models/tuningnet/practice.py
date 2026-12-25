"""Practice for the judge: SynthTab's guitars as the engine would hear them in a band, some written anew for another tuning, each
note with what the ear said of a real note.

One of our own songs lends to a whole passage: a guitarist's note takes from a note on the same string and fret, anyone else's
from a note of the same pitch that the tab doesn't have. A fret says the same whatever the string is tuned to, so our few songs
do for practice in any tuning.

python -m models.tuningnet.practice --jobs 40         # writes the passages without sound"""
import argparse
import pickle
from multiprocessing import get_context

import numpy as np
import torch

from leadsheet.guitar.tuning import STANDARD
from leadsheet.guitar.tuningnet import FRETS, LEAST, LENGTH, about
from ..common import synthtab
from ..stringnet import data
from ..tuning import train as tuning
from . import realtabs, ways

FILE, REAL = data.FOLDER / "tuning-practice.npz", data.FOLDER / "tuning-practice-real.npz"
VIEWS = 16          # passages of each guitar in a real tab
TABS = .35          # the share of the practice that comes from real tabs
TRIES = 4
ANEW = np.array([*tuning.ANEW, *[.07] * (len(ways.RARE) - 1), .03])     # how often a guitar is written anew for each kind
ANEW = ANEW / ANEW.sum()
SHOWN = [.3, .16, .1, .1, .1, .06, *[.18 / len(ways.RARE)] * len(ways.RARE)]    # and how often each is shown


def sure_of(songs):
    """how sure the engine was of the guitar's notes and of the rest, song by song"""
    out = []
    for d in songs:
        own, sure = d["string"] >= 0, d["rows"][:, 3]
        if own.sum() >= 100:
            rest = sure[~own]
            out.append([sure[own], rest, rest])
    return out


def from_tab(job):
    """passages of one real tab: [(which guitar's tuning, rows as `tuning.as_heard` gives them)]"""
    seed, (_, guitars, basses), sure = job
    rng, out = np.random.default_rng([seed, 7]), []
    long = 1.3 * tuning.MOMENTS * tuning.finder.STEP
    for k, (notes, _, opens) in enumerate(guitars):
        for _ in range(VIEWS):
            start = notes[0, 0] + rng.random() * .8 * max(notes[-1, 0] - notes[0, 0] - long / 2, 0)
            rows = tuning.as_heard(rng, ("", guitars, basses), k, start, start + long, sure)
            if rows is not None:
                out.append((opens, (rows - (start, start, 0, 0, 0)).astype(np.float32)))
    return out


def write_real(jobs, songs):
    """the same of the tabs of realtabs.py, each with its artist's fold"""
    tabs, sure = pickle.loads(realtabs.FILE.read_bytes()), sure_of(songs)
    with get_context("fork").Pool(jobs) as pool:
        made = [(f, o, r) for (f, _, _), some in zip(tabs, pool.imap(from_tab, ((i, s, sure) for i, s in enumerate(tabs)), chunksize=4)) for o, r in some]
    made = [(f, o, r[r[:, 3] > LEAST]) for f, o, r in made]
    made = [(f, o, r[np.lexsort((r[:, 2], r[:, 0]))]) for f, o, r in made if len(r) >= 100]
    np.savez(REAL, notes=np.concatenate([r for *_, r in made]).astype(np.float32), at=np.cumsum([0] + [len(r) for *_, r in made]),
             opens=np.array([o for _, o, _ in made]), folds=np.array([f for f, *_ in made]))
    print(len(made), "passages of real tabs")


def write(jobs, songs):
    synthtab.FILE = next(f for f in (synthtab.FILE, data.FOLDER / "synthtab.pkl") if f.exists())
    sure, player, every = sure_of(songs), tuning.Player(ways.STEPS, ways.HOME, ANEW), synthtab.songs()
    with get_context("fork").Pool(jobs) as pool:
        made = sum(pool.imap(tuning.practice, ((i, s, sure, player) for i, s in enumerate(every)), chunksize=20), [])
    made = [(k, r[(r[:, 3] > LEAST)]) for k, r in made]
    made = [(k, r[np.lexsort((r[:, 2], r[:, 0]))]) for k, r in made if len(r) >= 100]
    np.savez(FILE, notes=np.concatenate([r for _, r in made]).astype(np.float32), at=np.cumsum([0] + [len(r) for _, r in made]),
             kinds=np.array([k for k, _ in made], np.int8))
    print(len(made), "passages", np.bincount([k for k, _ in made]))


def told(d, k=slice(None)):
    return about(d["rows"][k], d["low"][k], d["whose"][k])


class Lenders:
    """The heard notes of our songs, to be borrowed by (song, string and fret) or (song, pitch)."""

    def __init__(self, songs, where):
        keys, ears, abouts = [], [], []
        for i, d in enumerate(songs):
            pitch, string = d["rows"][:, 2].astype(int), d["string"]
            fret = pitch - d["opens"][string.clip(0)]
            own = (string >= 0) & (fret >= 0) & (fret < FRETS)
            keep = own | (string < 0)
            keys.append(np.where(own, string * FRETS + fret, 128 + pitch.clip(0, 127))[keep] + 256 * i)
            ears.append(d["ear"][keep])
            abouts.append(told(d)[keep, 3:])
        key = np.concatenate(keys)
        order = np.argsort(key, kind="stable")
        self.count = torch.from_numpy(np.bincount(key, minlength=256 * len(songs))).to(where)
        self.first = self.count.cumsum(0) - self.count
        self.ear, self.about = (torch.from_numpy(np.concatenate(x)[order]).to(where) for x in (ears, abouts))
        self.songs = len(songs)

    def lend(self, own, string, fret, pitch):
        b, n = pitch.shape
        key = torch.where(own, string * FRETS + fret, 128 + pitch.clamp(0, 127))
        row, there = torch.zeros_like(key), torch.zeros_like(own)
        for _ in range(TRIES):
            k = torch.randint(self.songs, (b, 1), device=key.device) * 256 + key
            many = self.count[k]
            at = self.first[k] + (torch.rand(b, n, device=key.device) * many).long().clamp(max=(many - 1).clamp(min=0))
            new = ~there & (many > 0)
            row = torch.where(new, at, row)
            there |= new
        return self.ear[row] * there[..., None, None], self.about[row] * there[..., None]


class Passages:
    """Passages of SynthTab, lent to by `lenders`."""

    def __init__(self, lenders, where, fold=None):
        """`fold`: the artists left out, of the real tabs; None: no real tabs"""
        with np.load(FILE) as f:
            practice = torch.from_numpy(f["notes"])
            self.at, self.kinds = torch.from_numpy(f["at"]).to(where), torch.from_numpy(f["kinds"]).long().to(where)
        self.lenders, self.where = lenders, where
        self.steps = torch.from_numpy(ways.STEPS).to(where)
        weight = torch.tensor(SHOWN, device=where)
        self.weight = (weight / torch.bincount(self.kinds, minlength=len(weight)).clamp(min=1))[self.kinds]
        self.opens = torch.tensor(STANDARD, device=where) + self.steps[self.kinds]
        if fold is None:
            self.notes = practice.to(where)
        else:
            with np.load(REAL) as f:
                notes, at, opens, folds = (f[k] for k in ("notes", "at", "opens", "folds"))
            steps = opens - np.array(STANDARD)
            _, which, count = np.unique(steps - np.median(steps, 1, keepdims=True).round(), axis=0, return_inverse=True, return_counts=True)
            real = torch.from_numpy(count[which.ravel()] ** -.6 * (folds != fold)).to(where).float()   # rare tunings more than their share
            self.weight = torch.cat((self.weight / self.weight.sum() * (1 - TABS), real / real.sum() * TABS))
            self.at = torch.cat((self.at, self.at[-1] + torch.from_numpy(at[1:]).to(where)))
            # Concatenating on the GPU briefly costs another 10 GiB per fold.
            self.notes = torch.empty((len(practice) + len(notes), practice.size(1)), dtype=practice.dtype, device=where)
            self.notes[:len(practice)].copy_(practice)
            self.notes[len(practice):].copy_(torch.from_numpy(notes))
            self.opens = torch.cat((self.opens, torch.from_numpy(opens).to(where)))

    def draw(self, b):
        """time, pitch, note, ear, there, the open strings, and the string of each note (6: not the guitar's)"""
        which = torch.multinomial(self.weight, b, replacement=True)
        first, long = self.at[which], self.at[which + 1] - self.at[which]
        start = (torch.rand(b, device=self.where) * (long - LENGTH).clamp(min=0)).long()
        i = start[:, None] + torch.arange(LENGTH, device=self.where)
        there = i < long[:, None]
        rows = self.notes[first[:, None] + torch.where(there, i, 0)]
        opens = self.opens[which]
        pitch, string = rows[..., 2].long(), rows[..., 4].long()
        fret = pitch - opens.gather(1, string.clamp(min=0))
        own = (string >= 0) & (fret >= 0) & (fret < FRETS)
        by = torch.randint(-5, 6, (b, 1), device=self.where)         # tuned down, or with a capo
        ear, low = self.lenders.lend(own, string.clamp(min=0), fret.clamp(0, FRETS - 1), pitch + by * ~own)
        sure = rows[..., 3].clamp(1e-3, 0.999)
        note = torch.cat((torch.stack((torch.logit(sure) / 3, (rows[..., 1] - rows[..., 0]).clamp(max=2), sure), 2), low), 2)
        there &= torch.rand(there.shape, device=self.where) > 0.15 * torch.rand(b, 1, device=self.where)
        time = rows[..., 0] * torch.empty(b, 1, device=self.where).uniform_(.8, 1.25)
        return time, pitch + by, note, ear, there, opens + by, torch.where(own, string, 6)


def whole(d, least=LEAST):
    """One of our songs, all of its notes, as numpy arrays in the same order as `Passages.draw` gives them (without `there`)."""
    k = d["rows"][:, 3] > least
    rows, string = d["rows"][k], d["string"][k]
    return rows[:, 0].astype(np.float32), rows[:, 2].astype(np.int64), told(d, k), d["ear"][k], np.where(string >= 0, string, 6)


def main():
    from .vote import songs
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--jobs", type=int, default=20)
    ask.add_argument("--real", action="store_true", help="only the passages of real tabs")
    a = ask.parse_args()
    ours = songs()
    if not a.real:
        write(a.jobs, ours)
    write_real(a.jobs, ours)


if __name__ == "__main__":
    main()
