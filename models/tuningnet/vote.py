"""The plainest way to use the ear: every note votes for the tunings in which it would lie where the ear hears it.

python -m models.tuningnet.vote EAR ...     # on songs the ear never heard, against today's finder"""
import sys

import numpy as np
import torch

from leadsheet.guitar import stringnet, tuningfinder
from leadsheet.guitar.tuning import STANDARD
from ..common.folds import fold
from . import ear
from .songs import HEARD

OPENS = np.array([g.open for _, _, g in tuningfinder.GUITARS])
OFTEN = (.3, .4, .5, .6)       # how sure a note must be the guitar's


def songs():
    out = []
    for path in sorted(HEARD.glob("*.npz")):
        with np.load(path) as f:
            out.append({**{k: f[k] for k in f.files}, "id": path.stem, "fold": fold(str(f["artist"]))})
    listen(out)
    return out


def listen(songs):
    """Adds what the network for the raw spectrum (lownet.py) says of each note: struck here, sounding here."""
    made = {}
    for path in (ear.RUNS / "lownet").glob("fold*.npz"):
        with np.load(path) as f:
            made.update({i: f[i] for i in f.files})
    for d in songs:
        if d["id"] in made:
            h, rows = made[d["id"]].astype(np.float32), d["rows"]
            with np.load(HEARD.with_name("tuning-spectra") / f"{d['id']}.npz") as f:
                step, faster = float(f["step"]), float(f["faster"])
            p = (rows[:, 2].astype(int) - 22).clip(0, h.shape[1] - 1)
            at = (rows[:, 0] / faster / step).astype(int)
            near = np.clip(at[:, None] + np.arange(-1, 9), 0, h.shape[2] - 1)
            d["whose"] = np.stack([h[0][p[:, None], near[:, :5]].max(1), h[1][p[:, None], near[:, 2:]].mean(1)], 1)


def heard(name, d, where):
    """notes x 6 x FRETS: chances, by the ear that never heard the artist"""
    path = ear.RUNS / name / f"fold{d['fold']}.pt"
    state = torch.load(path, map_location="cpu")
    net = ear.Ear("a.2.weight" in state, told="blind" not in name).to(where)
    net.load_state_dict(state)
    pitch = d["rows"][:, 2].astype(int)
    x = stringnet.inputs({**d, "pitch": pitch, "opens": np.array(STANDARD)})
    x = {k: torch.as_tensor(np.asarray(v)).to(where) for k, v in x.items()}
    x["midi"] = torch.as_tensor(pitch).to(where)
    return np.exp(ear.says(net.float(), x, torch.arange(len(pitch), device=where)).numpy())


def votes(chance, pitch, opens):
    """notes x tunings: how likely what the ear says is under each tuning"""
    fret = pitch[:, None, None] - opens[None]
    good = (fret >= 0) & (fret < ear.FRETS)
    n, s = np.arange(len(pitch))[:, None, None], np.arange(6)[None, None]
    return (chance[n, s, np.clip(fret, 0, ear.FRETS - 1)] * good).sum(2)


def main():
    where, all_songs = "cuda" if torch.cuda.is_available() else "cpu", songs()
    truth = np.array([next((k for k, o in enumerate(OPENS) if (o == d["opens"]).all()), -1) for d in all_songs])
    same = lambda k, d: tuple(OPENS[k]) == tuple(d["opens"])
    old = np.array([same(d["finder"].argmax(), d) for d in all_songs])
    print(f"{len(all_songs)} songs, {(truth >= 0).sum()} in a tuning on the list; today's finder {old.sum()} right")
    for name in sys.argv[1:]:
        likes = []
        for d in all_songs:
            pitch, sure = d["rows"][:, 2].astype(int), d["rows"][:, 3]
            v = votes(heard(name, d, where), pitch, OPENS)
            likes.append(np.stack([(np.log(0.02 + v) * (sure > least)[:, None]).sum(0) / np.sqrt((sure > least).sum() + 1) for least in OFTEN]))
        for i, least in enumerate(OFTEN):
            line = []
            for much in (0, .1, .2, .4, .8, 1.6, 3, 100):
                ok = np.array([same((d["finder"] + much * l[i]).argmax(), d) for d, l in zip(all_songs, likes)])
                line.append(f"{much:g}: {ok.sum()} (+{(ok & ~old).sum()} -{(old & ~ok).sum()})")
            print(f"{name:10s} surer than {least}:  " + "  ".join(line), flush=True)


if __name__ == "__main__":
    main()
