"""Listen to 32 adjacent clips at once, without the tab's ordering of simultaneous notes.

python -m experiments.string_sound.listen passage32 --why "Can changes in tone place the hand?"
python -m models.stringnet.whole weigh together --runs g48-5k even passage32
"""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn

from models.stringnet import data, model, train, whole

LENGTH = 32
SHARES = {"songs": .32, "new": .06, "band": .54, "guitarset": .08}


def order(d):
    """Row numbers in playing order and the start of each new guitar. No string labels as inputs."""
    track = d.get("track", np.zeros(len(d["pitch"]), int))
    song = d.get("song", np.zeros(len(track), int))
    t = d["start"] if "start" in d else d["t"]
    i = np.lexsort((d["pitch"], t, track, song))
    first = np.r_[0, 1 + np.flatnonzero((track[i[1:]] != track[i[:-1]]) | (song[i[1:]] != song[i[:-1]]))]
    return i, first


def windows(d, length=LENGTH):
    """Start a window at every possible note, without crossing songs or players."""
    i, first = order(d)
    end = np.repeat(np.r_[first[1:], len(i)], np.diff(np.r_[first, len(i)]))
    starts = np.flatnonzero(np.arange(len(i)) + length <= end)
    return i[starts[:, None] + np.arange(length)]


@torch.no_grad()
def describe(net, notes, rows):
    """A fixed ear learned without songs, plus the attack, decay and shape of each overtone."""
    picture, env, overlap, near, midi, fret = model.batch(notes, rows, next(net.parameters()).device)
    sound = net.a(net.conv(torch.cat((picture, overlap[:, None]), 1)))
    peak = picture.amax(-1)
    early = peak[:, 1:4].mean(1)
    change = torch.cat((early, early - peak[:, 0], peak[:, 5:7].mean(1) - early,
                        picture[:, 7, :, 10:14].mean(-1) - picture[:, 7, :, 4:8].mean(-1),
                        overlap.amax(-1), env[:, 1] - env[:, 0], env[:, 2]), 1)
    pitch = nn.functional.one_hot((midi - model.LOWEST).clamp(0, model.PITCHES - 1), model.PITCHES)
    can = (fret >= 0) & (fret <= model.FRETS)
    return torch.cat((sound, change, pitch, near, fret.clamp(-12, 24) / 12, (fret == 0), can), 1)


def features(net, notes):
    return torch.cat([describe(net, notes, i) for i in torch.arange(len(notes["midi"])).split(1024)])


class Passage(nn.Module):
    """Judge one note, then correct it by the other notes and its colour relative to theirs."""

    def __init__(self, size):
        super().__init__()
        self.tone = nn.Sequential(nn.LayerNorm(256), nn.Dropout(.35), nn.Linear(256, 64))
        self.each = nn.Sequential(nn.Linear(size - 256 + 64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(.35))
        self.local = nn.Linear(128, 6)
        self.read = nn.GRU(128 + 64, 80, batch_first=True, bidirectional=True)
        self.adjust = nn.Sequential(nn.Dropout(.3), nn.Linear(160, 6))

    def forward(self, x):
        tone = self.tone(x[..., :256])
        local = self.each(torch.cat((tone, x[..., 256:]), -1))
        relative = tone - tone.mean(1, keepdim=True)
        context, _ = self.read(torch.cat((local, relative), -1))
        can = x[..., -6:].bool()
        alone = self.local(local)
        return (alone + self.adjust(context)).masked_fill(~can, model.NO), alone.masked_fill(~can, model.NO)


def draw(mix, fold, steps, batch):
    """A draw selects an entire window, with the held-out artists (including backings) excluded."""
    weight = mix.weights(fold)
    blocks, probability = [], []
    for name, share in mix.shares.items():
        rows = mix.at[name][windows(mix.known[name])]
        rows = rows[(weight[rows] > 0).all(1)]
        if not len(rows):
            raise ValueError(f"No passages left for {name} without fold {fold}")
        w = weight[rows].mean(1)
        probability.append(w * share / w.sum())
        blocks.append(rows)
    which = torch.multinomial(torch.from_numpy(np.concatenate(probability)), steps * batch, replacement=True)
    return torch.from_numpy(np.concatenate(blocks))[which].reshape(steps, batch, LENGTH)


def fit(x, y, batches):
    net = Passage(x.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .002, total_steps=len(batches))
    for block in batches:
        rows = block.to(x.device)
        said, alone = net(x[rows])
        target = y[rows].flatten()
        loss = sum(w * nn.functional.cross_entropy(logit.flatten(0, 1), target) for logit, w in ((said, 1), (alone, .5)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        schedule.step()
    return net.eval()


@torch.no_grad()
def predict(net, x, d):
    """Overlap by half a window. Even short tracks and the final notes get a prediction."""
    i, first = order(d)
    total = x.new_zeros(len(x), 6)
    count = x.new_zeros(len(x), 1)
    for track in np.split(i, first[1:]):
        n = min(len(track), LENGTH)
        starts = np.unique(np.r_[np.arange(0, len(track) - n, LENGTH // 2), len(track) - n])
        rows = torch.as_tensor(track[starts[:, None] + np.arange(n)], device=x.device)
        logits, _ = net(x[rows])
        total.index_add_(0, rows.flatten(), logits.flatten(0, 1))
        count.index_add_(0, rows.flatten(), x.new_ones(rows.numel(), 1))
    return (total / count).log_softmax(1).clamp(min=-12).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--why", required=True)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = "cpu" if args.cpu else "cuda"
    into = train.RUNS / args.name
    into.mkdir(exist_ok=False)
    ear = model.like(torch.load(train.RUNS / "first/net.pt", map_location="cpu", weights_only=True)).to(device).eval()
    mix = data.Mixture(SHARES)
    # Whole songs use the effective open strings, including the capo.
    for name in ("songs", "new"):
        d = mix.known[name]
        mix.notes["fret"][mix.at[name]] = torch.as_tensor(d["pitch"][:, None] - d["tuning"] - d["capo"][:, None])
    setup = dict(shares=SHARES, evenly=False, steps=args.steps, batch=args.batch, length=LENGTH,
                 commit=train.commit(), clips=mix.size, why=args.why)
    setup["from"] = "first"
    (into / "setup.json").write_text(json.dumps(setup, indent=1) + "\n")
    x, y = features(ear, mix.notes), mix.notes["string"].to(device)
    print(f"{len(x)} clips ready", flush=True)
    for k in range(data.FOLDS):
        torch.manual_seed(k)
        began = time.time()
        net = fit(x, y, draw(mix, k, args.steps, args.batch))
        torch.save({n: v.cpu() for n, v in net.state_dict().items()}, into / f"fold{k}.pt")
        rows = mix.heard_later(k)
        said = predict(net, x[rows], {n: v[rows] for n, v in mix.songs.items()})
        np.save(into / f"fold{k}.npy", said)
        for song, artist in whole.known().items():
            if data.fold(artist) != k:
                continue
            d = whole.read(song, "notes")
            notes = {n: torch.from_numpy(d[n]) for n in whole.CLIPS}
            notes.update(midi=torch.as_tensor(d["pitch"]).long(), fret=torch.as_tensor(d["pitch"][:, None] - d["opens"]).long())
            np.save(whole.FOLDER / f"{song}.{args.name}.npy", predict(net, features(ear, notes), d))
        print(f"fold {k}, {time.time() - began:.0f} seconds", flush=True)
    print(train.record(args.name, setup, mix.songs))


if __name__ == "__main__":
    main()
