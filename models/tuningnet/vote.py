"""The plainest way to use the ear: every note votes for the tunings in which it would lie where the ear hears it.

python -m models.tuningnet.vote EAR ...     # on songs the ear never heard, against today's finder"""
import sys

import numpy as np
import torch

from benchmark import catalog
from benchmark.admission import passes
from leadsheet.guitar import stringnet, tuningfinder, tuningnet
from leadsheet.guitar.tuning import STANDARD
from ..common.folds import fold
from . import ear
from .songs import HEARD

OPENS = np.array([g.open for _, _, g in tuningfinder.GUITARS])
OFTEN = (.3, .4, .5, .6)       # how sure a note must be the guitar's


def songs(held=None):
    folder = HEARD if held is None else HEARD / f"fold{held}"
    paths = sorted(folder.glob("*.npz"))
    ids = {p.stem for p in paths}
    passes.demand(ids, str(folder))
    artists = {s.id: s.artist for s in catalog.train_songs()}
    if not ids or not ids <= artists.keys():
        raise ValueError(f"Expected only train songs in {folder}")
    if held is not None and ids != {p.stem for p in HEARD.glob("*.npz")}:
        raise ValueError(f"Incomplete tuning inputs for fold {held}")
    out = []
    for path in paths:
        with np.load(path) as f:
            if str(f["artist"]) != artists[path.stem]:
                raise ValueError(f"Artist changed for {path.stem}")
            out.append({**{k: f[k] for k in f.files}, "id": path.stem, "fold": fold(str(f["artist"]))})
    if held is None:
        listen(out)
    else:
        net = tuningnet.LowNet()
        net.load_state_dict(torch.load(ear.RUNS / "lownet" / f"fold{held}.pt", map_location="cpu", weights_only=True))
        net.cuda().eval()
        for d in out:
            d["listener_fold"] = held
            with np.load(HEARD.with_name("tuning-spectra") / f"{d['id']}.npz") as f:
                x = f["x"].astype(np.float32)
                heard = net.hears(x)
                d["whose"] = tuningnet.whose(heard, d["rows"], float(f["faster"]))
                d["chroma"] = tuningnet.chroma(x)
                d["low_notes"] = tuningnet.low_notes(heard)
    return out


def listen(songs):
    """Adds what the network for the raw spectrum (lownet.py) says of each note: struck here, sounding here."""
    made = {}
    for path in (ear.RUNS / "lownet").glob("fold*.npz"):
        with np.load(path) as f:
            made.update({i: f[i] for i in f.files})
    for d in songs:
        if d["id"] in made:
            with np.load(HEARD.with_name("tuning-spectra") / f"{d['id']}.npz") as f:
                d["whose"] = tuningnet.whose(made[d["id"]].astype(np.float32), d["rows"], float(f["faster"]))


def heard(name, d, where):
    """notes x 6 x FRETS: chances, by the ear that never heard the artist"""
    path = ear.RUNS / name / f"fold{d.get('listener_fold', d['fold'])}.pt"
    state = torch.load(path, map_location="cpu")
    net = tuningnet.Ear("a.2.weight" in state, told="blind" not in name).to(where)
    net.load_state_dict(state)
    pitch = d["rows"][:, 2].astype(int)
    x = stringnet.inputs({**d, "pitch": pitch, "opens": np.array(STANDARD)})
    x = {k: torch.as_tensor(np.asarray(v)).to(where) for k, v in x.items()}
    x["midi"] = torch.as_tensor(pitch).to(where)
    return np.exp(net.float().says(x, torch.arange(len(pitch), device=where)).numpy())


def votes(chance, pitch, opens):
    """notes x tunings: how likely what the ear says is under each tuning"""
    fret = pitch[:, None, None] - opens[None]
    good = (fret >= 0) & (fret < tuningnet.FRETS)
    n, s = np.arange(len(pitch))[:, None, None], np.arange(6)[None, None]
    return (chance[n, s, np.clip(fret, 0, tuningnet.FRETS - 1)] * good).sum(2)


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
