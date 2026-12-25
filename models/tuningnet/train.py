"""Train the judge (leadsheet/guitar/tuningnet.py), and see how often it finds the tuning of songs by artists that nothing here has heard.

python -m models.tuningnet.train NAME --ear EAR --fold K [--steps 6000] [--deaf]
python -m models.tuningnet.train NAME --all  # repeat a saved setup on all train songs
python -m models.tuningnet.train NAME --score"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from leadsheet.guitar import tuningnet
from leadsheet.guitar.tuning import STANDARD
from leadsheet.guitar.tuningnet import FRETS, LENGTH, Judge
from ..common.folds import FOLDS
from . import practice, vote, ways
from .practice import Lenders, Passages

RUNS = Path(__file__).with_name("weights")
OTHERS = 9             # wrong tunings each passage is judged under
STRING = 0.3           # what knowing the strings counts in training, next to knowing the tuning
OPENS = ways.WAYS


def wrong(b, opens, many, where, pool):
    """b x many wrong tunings: other kinds at the same place, the same kind elsewhere, and any"""
    kinds = pool[torch.randint(len(pool), (b, many), device=where)]
    by = opens - torch.tensor(STANDARD, device=where)
    place = by[:, 3:4]                                      # the D and G string are seldom retuned
    near, any_ = torch.randint(-3, 4, (b, many), device=where), torch.randint(-7, 8, (b, many), device=where)
    r = torch.rand(b, many, device=where)
    moved = torch.where(r < .35, 0, torch.where(r < .75, near, any_))
    out = torch.tensor(STANDARD, device=where) + kinds + (place + moved)[..., None]
    same = torch.rand(b, many, 1, device=where) < .3        # its own kind, elsewhere
    out = torch.where(same, opens[:, None] + torch.where(near == 0, 1, near)[..., None], out)
    return out


SHIFTS = 9             # how far away a tuning may be to be confused with


def confuse(name, fold, songs, where="cuda", many=1600):
    """What NAME takes for what, on practice: kinds x (kinds x places nearby), how likely it holds each wrong tuning to be"""
    known = [d for d in songs if d["fold"] != fold]
    passages = Passages(Lenders([d for d in known if (d["string"] >= 0).sum() > 100], where), where)
    size = json.loads((RUNS / name / "setup.json").read_text())
    net = Judge(*size["size"], sound=not size["deaf"]).to(where).eval()
    net.load_state_dict(torch.load(RUNS / name / ("all.pt" if fold is None else f"fold{fold}.pt")))
    kinds, standard = torch.from_numpy(ways.STEPS).to(where), torch.tensor(STANDARD, device=where)
    near = torch.arange(-SHIFTS, SHIFTS + 1, device=where)
    out, seen = torch.zeros(len(kinds), len(kinds), len(near), device=where), torch.zeros(len(kinds), device=where)
    passages.weight = 1 / torch.bincount(passages.kinds).float()[passages.kinds]          # every kind as often
    with torch.no_grad(), torch.autocast(where, torch.bfloat16):
        for _ in range(many // 4):
            t, pitch, note, ear, there, opens, _ = passages.draw(4)
            kind = (opens[:, None] - standard - kinds).float().std(2).argmin(1)
            by = (opens - standard - kinds[kind])[:, 0]
            tried = (standard + kinds[None, :, None] + (by[:, None, None] + near[None, None])[..., None]).flatten(1, 2)
            says = torch.cat([net(t.float(), pitch, note.float(), ear.float(), there, some)[0] for some in tried.split(95, 1)], 1).float()
            says = torch.where((tried == opens[:, None]).all(2), -1e4, says)
            out.index_add_(0, kind, torch.softmax(says, 1).view(len(says), len(kinds), -1))
            seen.index_add_(0, kind, torch.ones(len(says), device=where))
    return (out / seen[:, None, None].clamp(min=1)).cpu().numpy()


def hard(b, opens, many, where, table):
    """b x many wrong tunings, drawn as often as they were confused with the right one"""
    kinds, standard = torch.from_numpy(ways.STEPS).to(where), torch.tensor(STANDARD, device=where)
    apart = (opens[:, None] - standard - kinds).float()
    kind = (apart - apart.median(2, keepdim=True).values).abs().sum(2).argmin(1)
    by = (opens - standard - kinds[kind]).median(1).values
    pick = torch.multinomial(table[kind], many, replacement=True)
    return standard + kinds[pick // (2 * SHIFTS + 1)] + (by[:, None] + pick % (2 * SHIFTS + 1) - SHIFTS)[..., None]


def ours(songs, where, lenders):
    """batches of our own songs, half of the passages with the sound of others"""
    made = []
    for d in songs:
        t, p, note, ear, string = practice.whole(d)
        if len(p) >= 100:
            made.append([torch.from_numpy(np.asarray(x)).to(where) for x in (t, p, note, ear, string, d["opens"].astype(np.int64))])

    def draw(b):
        out = []
        for i in torch.randint(len(made), (b,)).tolist():
            t, p, note, ear, string, opens = made[i]
            a = int(torch.randint(max(len(p) - LENGTH, 0) + 1, ()))
            rows = torch.arange(a, a + LENGTH, device=where)
            there = rows < len(p)
            rows = rows.clamp(max=len(p) - 1)
            out.append((t[rows] - t[a], p[rows], note[rows], ear[rows], there, opens, string[rows]))
        out = [torch.stack(x) for x in zip(*out)]
        out[4] = out[4] & (torch.rand(b, LENGTH, device=where) > 0.3 * torch.rand(b, 1, device=where))
        fret = out[1] - out[5].gather(1, out[6].clamp(max=5))
        owned = (out[6] < 6) & (fret >= 0) & (fret < FRETS)
        ear, low = lenders.lend(owned, out[6].clamp(max=5), fret.clamp(0, FRETS - 1), out[1])
        lent = torch.rand(b, 1, 1, device=where) < .5
        out[2] = torch.cat((out[2][..., :3], torch.where(lent, low, out[2][..., 3:])), 2)
        out[3] = torch.where(lent[..., None], ear, out[3])
        return out
    return draw


def learn(name, fold, songs, steps, batch, pace, real, deaf, size, drop, table=None, tabs=False, where="cuda"):
    torch.manual_seed(fold if fold is not None else FOLDS)
    known = [d for d in songs if d["fold"] != fold]
    lenders = Lenders([d for d in known if (d["string"] >= 0).sum() > 100], where)
    # No real tab is assigned to FOLDS, so a full fit can draw from all of them.
    skip = fold if fold is not None else FOLDS
    passages, own = Passages(lenders, where, skip if tabs else None), ours(known, where, lenders)
    net = Judge(*size, drop=drop, sound=not deaf).to(where)
    fast = torch.compile(net)
    best = torch.optim.AdamW(net.parameters(), pace, weight_decay=0.05, fused=True)
    slope = torch.optim.lr_scheduler.OneCycleLR(best, pace, total_steps=steps, pct_start=0.1)
    if table is not None:
        table = torch.from_numpy(table).to(where).flatten(1).float() ** .7
    pool, began, seen = torch.from_numpy(ways.STEPS[:-1]).to(where), time.time(), []
    for step in range(steps):
        a, b = passages.draw(batch - real), own(real) if real else None
        t, pitch, note, ear, there, opens, string = [torch.cat(x) for x in zip(a, b)] if real else a
        easy = wrong(batch, opens, OTHERS if table is None else 3, where, pool)
        tried = torch.cat((opens[:, None], easy) if table is None else (opens[:, None], easy, hard(batch, opens, OTHERS - 3, where, table)), 1)
        again = (tried[:, 1:] == opens[:, None]).all(2)
        ear = ear * (torch.rand(batch, 1, 1, 1, device=where) > .1)
        with torch.autocast(where, torch.bfloat16):
            likes, strings = fast(t.float(), pitch, note.float(), ear.float(), there, tried)
        likes = torch.cat((likes[:, :1], likes[:, 1:].masked_fill(again, -1e4)), 1).float()
        loss = -torch.log_softmax(likes, 1)[:, 0].mean()
        if STRING:
            loss = loss + STRING * F.cross_entropy(strings[:, 0].float().flatten(0, 1), torch.where(there, string, -100).flatten(), ignore_index=-100)
        best.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        best.step()
        slope.step()
        if step % 10 == 0:
            right = likes.argmax(1) == 0
            seen.append(torch.stack((loss.detach(), right[:batch - real].float().mean(), right[batch - real:].float().mean() if real else loss.detach() * 0)))
        if (step + 1) % 500 == 0:
            x = torch.stack(seen).mean(0).tolist()
            seen = []
            print(f"{name} {fold}: {step + 1} steps, loss {x[0]:.3f}, right {100 * x[1]:.0f}% of the practice, {100 * x[2]:.0f}% of ours, {time.time() - began:.0f} s", flush=True)
    return net.eval()


def judged(net, d):
    """parts x tunings: how much each part of a song looks like each tuning"""
    time, pitch, note, heard, _ = practice.whole(d)
    return tuningnet.judged(net, time, pitch, note, heard, OPENS)


def perfect(d):
    """the song as if every note of the tab, and no other, had been heard: how far the notes alone can get"""
    from benchmark import catalog, tabs
    main = tabs.main_guitar(tabs.read(catalog.tab_of(d["id"])))
    rows = np.array(sorted((n.start, n.end, d["opens"][n.string] + n.fret, .95, n.string) for n in main.notes))
    many = len(rows)
    return {**d, "rows": rows[:, :4], "string": rows[:, 4].astype(int), "low": np.zeros((many, 11), np.float32), "whose": np.full((many, 2), .9, np.float32), "ear": np.zeros((many, 6, FRETS), np.float32)}


def kind(opens):
    steps = np.subtract(opens, STANDARD)
    alike = len(set(steps[1:])) == 1
    if len(set(steps)) == 1:
        return "standard" if steps[0] == 0 else "capo" if steps[0] > 0 else "lower"
    if alike and steps[0] == steps[1] - 2:
        return "drop"
    return "open" if any((o == opens).all() for o in OPENS[:ways.KNOWN]) else "unlisted"


def score(names, songs):
    truth = [tuple(d["opens"]) for d in songs]
    folds, kinds = np.array([d["fold"] for d in songs]), np.array([kind(d["opens"]) for d in songs])
    old = np.array([ways.finder(d["finder"]) for d in songs])
    at = np.array([next((k for k, o in enumerate(OPENS) if tuple(o) == t), -1) for t in truth])

    def right(x):
        return np.array([tuple(OPENS[k]) == t for k, t in zip(x.argmax(1), truth)])

    def tell(what, ok):
        print(f"{what:28s} {ok.sum():3d} of {len(ok)}  " + ", ".join(f"{k} {ok[kinds == k].sum()}/{(kinds == k).sum()}" for k in ("standard", "drop", "lower", "capo", "open", "unlisted"))
              + f"   (+{(ok & ~right(old)).sum()} -{(right(old) & ~ok).sum()})")
    tell("today's finder", right(old))
    norm = lambda x: x - np.logaddexp.reduce(x, 1, keepdims=True)
    total = []
    for name in names:
        with np.load(RUNS / name / "says.npz") as f:
            parts = [f[d["id"]] for d in songs]
        for how, x in (("mean", np.array([p.mean(0) for p in parts])),):
            tell(f"{name} alone ({how})", right(x))
            total.append(x)
            mixed = np.zeros_like(old)
            much = np.linspace(0, 6, 61)
            chosen = []
            for k in range(FOLDS):
                rows = (folds != k) & (at >= 0)
                loss = [-norm(a * old + m * x)[rows, at[rows]].mean() for a in (.5, 1.) for m in much]
                i = int(np.argmin(loss))
                a, m = (.5, 1.)[i // len(much)], much[i % len(much)]
                chosen.append((a, round(m, 1)))
                mixed[folds == k] = (a * old + m * x)[folds == k]
            tell(f"{name} with the finder", right(mixed))
            print("   ", chosen)


def collect(folder, songs):
    """Only combine complete predictions from the right artist folds."""
    made = {}
    for k in range(FOLDS):
        expected = {d["id"] for d in songs if d["fold"] == k}
        with np.load(folder / f"fold{k}.npz") as f:
            if set(f.files) != expected:
                raise ValueError(f"{folder.name} fold {k}: predictions do not match the held-out songs")
            for i in f.files:
                parts = f[i]
                if parts.ndim != 2 or not len(parts) or parts.shape[1] != len(OPENS) or not np.isfinite(parts).all():
                    raise ValueError(f"{folder.name} fold {k}: invalid tuning predictions for {i}")
                made[i] = parts
    np.savez(folder / "says.npz", **made)


def main():
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("name", nargs="+")
    ask.add_argument("--fold", type=int, choices=range(FOLDS))
    ask.add_argument("--all", action="store_true", help="refit one saved judge on all train artists, for validation only")
    ask.add_argument("--ear", default="blind")
    ask.add_argument("--steps", type=int, default=3000)
    ask.add_argument("--batch", type=int, default=48)
    ask.add_argument("--real", type=int, default=8, help="how many of a batch are our own songs")
    ask.add_argument("--pace", type=float, default=6e-4)
    ask.add_argument("--size", type=int, nargs=2, default=[192, 4], metavar=("WIDTH", "LAYERS"))
    ask.add_argument("--drop", type=float, default=.1)
    ask.add_argument("--tabs", action="store_true", help="a part of the practice from real tabs (realtabs.py)")
    ask.add_argument("--hard", help="the run whose mistakes on practice choose the wrong tunings")
    ask.add_argument("--deaf", action="store_true")
    ask.add_argument("--score", action="store_true")
    ask.add_argument("--perfect", action="store_true", help="NAME's networks on the tab's own notes, without sound")
    a = ask.parse_args()
    if a.all:
        if a.fold is not None or a.score or a.perfect or len(a.name) != 1:
            ask.error("--all needs one saved run and no other mode")
        setup = json.loads((RUNS / a.name[0] / "setup.json").read_text())
        vars(a).update({k: setup[k] for k in ("ear", "steps", "batch", "pace", "real", "size", "drop", "deaf")})
        a.tabs, a.hard = setup.get("tabs", False), setup.get("hard")
    elif a.fold is None and not (a.score or a.perfect):
        ask.error("choose --fold K, --all, --score or --perfect")
    torch.set_float32_matmul_precision("high")
    songs = vote.songs(a.fold)
    if a.perfect:
        into = RUNS / f"{a.name[0]}-perfect"
        into.mkdir(exist_ok=True)
        size = json.loads((RUNS / a.name[0] / "setup.json").read_text())
        for k in range(FOLDS):
            net = Judge(*size["size"], sound=not size["deaf"]).cuda().eval()
            net.load_state_dict(torch.load(RUNS / a.name[0] / f"fold{k}.pt"))
            np.savez(into / f"fold{k}.npz", **{d["id"]: judged(net.float(), perfect(d)) for d in songs if d["fold"] == k})
        a.name, a.score = [into.name], True
    if a.score:
        for name in a.name:
            collect(RUNS / name, songs)
        return score(a.name, songs)
    name, into = a.name[0], RUNS / a.name[0]
    into.mkdir(parents=True, exist_ok=True)
    for d in songs:
        d["ear"] = np.log(np.maximum(vote.heard(a.ear, d, "cuda"), 1e-6))
    usual = np.mean([d["ear"].mean(0) for d in songs if d["fold"] != a.fold], 0)
    for d in songs:
        d["ear"] = ((d["ear"] - usual) / 3).clip(-2, 2).astype(np.float32)
    torch.manual_seed(a.fold if a.fold is not None else FOLDS)
    table = confuse(a.hard, a.fold, songs) if a.hard else None
    if table is not None:
        for k in range(3):
            best = np.argsort(-table[k].ravel())[:4]
            print(ways.NAMES[k], "taken for", [(ways.NAMES[i // (2 * SHIFTS + 1)], int(i % (2 * SHIFTS + 1) - SHIFTS), round(float(table[k].ravel()[i]), 2)) for i in best], flush=True)
    net = learn(name, a.fold, songs, a.steps, a.batch, a.pace, a.real, a.deaf, a.size, a.drop, table, a.tabs)
    state = {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}
    if a.all:
        torch.save(state, into / "all.pt")
        return
    torch.save(state, into / f"fold{a.fold}.pt")
    (into / "setup.json").write_text(json.dumps(vars(a) | {"fold": None}, indent=1) + "\n")
    predictions = {d["id"]: judged(net, d) for d in songs}
    np.savez(into / f"fold{a.fold}.npz", **{d["id"]: predictions[d["id"]] for d in songs if d["fold"] == a.fold})
    np.savez(into / f"calibration{a.fold}.npz", ids=[d["id"] for d in songs], usual=usual,
             finder=[d["finder"] for d in songs], judge=[predictions[d["id"]].mean(0)[:, None] for d in songs],
             chroma=[d["chroma"] for d in songs], low=[d["low_notes"] for d in songs])


if __name__ == "__main__":
    main()
