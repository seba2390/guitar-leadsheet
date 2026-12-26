"""Can real training rescue the direct model? Compare equal real updates with and without practice."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import run, score, tabs
from experiments.attacks.replay import others, window
from experiments.attribution.replay import ROOT
from models.common.folds import fold, FOLDS
from .direct import device, pick, inputs, measure, model, features, filters, KEYS, PITCH, CROP
from .practice import HOP, FPS, roster, down, read


def labels(notes, fit, speed, frames):
    y = np.zeros((2, frames, KEYS), np.float32)
    for n in notes:
        p = n.midi - PITCH
        if not 0 <= p < KEYS:
            continue
        a, b = round(fit(n.start)*speed*FPS), round(fit(n.end)*speed*FPS)
        if 0 <= a < frames:
            y[0, max(0, a-2):a+3, p] = 1
            y[1, a:max(a+1, b), p] = 1
    return y


def prepare(s):
    row = inputs(s)
    if row is None:
        return
    tab, fit, raw, full, alone, cents, speed = row
    ix = filters(cents, "cuda")
    views = []
    for path in (full, alone):
        audio = device(down(read(path)))
        audio = F.pad(audio, (FPS*HOP, CROP*HOP)).unfold(1, CROP*HOP, HOP*FPS).transpose(0, 1)
        views.append(torch.cat([features(x, ix).half() for x in audio.split(32)]))
    x = torch.stack(views, 1)
    frames = len(x)*FPS
    target = labels(tabs.main_guitar(tab).notes, fit, speed, frames)
    other = labels(others(tab), fit, speed, frames)
    # Weak supervision from the tab. Attacks with no label carry less weight.
    weight = np.where(target > 0, 1., np.where(other > 0, .85, .3))
    def clips(a):
        return F.pad(device(a), (0, 0, FPS, 0)).unfold(1, CROP, FPS).permute(1, 0, 3, 2).half()
    valid = run.taught(tab, fit, (np.arange(len(x))-1)/speed, 2/speed)
    return dict(x=x, y=clips(target), w=clips(weight), valid=valid, row=row, k=fold(s.artist))


def fit_model(training, k, init, steps, seed):
    torch.manual_seed(seed + k)
    net = model()
    if init != "scratch":
        net.load_state_dict(torch.load(ROOT / init / f"{k}.pt", weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, .0015, steps, pct_start=.1)
    pos = device([2.5, 1.]).view(1, 2, 1, 1)
    for i in range(steps):
        index = pick(len(training), 24)
        x, y, w = training[index].float().split([64, 2, 2], dim=1)
        # Reuse the same reader on either view. No pitch maps or chooser outputs.
        b = torch.arange(len(x), device=x.device)
        x = x.view(len(x), 2, 32, CROP, KEYS)[b, pick(2, len(x))]
        shift = pick(11, len(x)) - 5
        p = torch.arange(KEYS, device=x.device)[None] + shift[:, None]
        valid = (p >= 0) & (p < KEYS)
        def move(v):
            return v.gather(3, p[:, None, None].clamp(0, KEYS-1).expand_as(v)) * valid[:, None, None]
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(net(move(x)), move(y), move(w), pos_weight=pos)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, data):
    tab, fit, raw, _, _, _, speed = data["row"]
    logits = torch.cat([net(x.float())[:, 0, FPS//2:FPS+FPS//2] for x in data["x"].flatten(0, 1).split(64)])
    logits = logits.view(-1, 2, FPS, KEYS).transpose(0, 1).flatten(1, 2)
    scores = []
    for z in [*logits, logits.mean(0)]:
        peak = F.max_pool2d(z[None], (7, 1), 1, (3, 0))[0]
        est = [dict(pitch=int(p+PITCH), start=float((t-FPS//2)/(FPS*speed)))
               for t, p in ((peak == z) & (z > 0)).nonzero().cpu().numpy()]
        accepted = window(tab, fit, est)
        pairs = score.match(fit, tabs.main_guitar(tab).notes, raw+accepted)
        new = {id(e) for e in accepted}
        # Count independent attacks far from *any* same-pitch raw proposal.
        times = {}
        for e in raw:
            times.setdefault(e["pitch"], []).append(e["start"])
        novel = {id(e) for e in accepted if all(abs(t-e["start"]) > .1 for t in times.get(e["pitch"], []))}
        hits = sum(id(e) in novel for _, e in pairs)
        scores.append([*measure(tab, fit, est, raw), hits/max(1, len(novel)), len(novel)/len(new) if new else 0])
    return np.array(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--steps", type=int, default=850)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--init", nargs="+", default=["scratch", "exact", "studio"])
    args = parser.parse_args()
    start = perf_counter()
    target = ROOT / args.tag
    target.mkdir()
    rows = {}
    for s in roster():
        data = prepare(s)
        if data:
            rows[s.id] = data
    print(len(rows), "aligned", perf_counter()-start)
    for k in range(FOLDS):
        train = torch.cat([torch.cat([r["x"].flatten(1, 2), r["y"], r["w"]], 1)[r["valid"]]
                           for r in rows.values() if r["k"] != k])
        for init in args.init:
            net = fit_model(train, k, init, args.steps, args.seed)
            results = {sid: evaluate(net, r).tolist() for sid, r in rows.items() if r["k"] == k}
            (target / f"{init}{k}.json").write_text(json.dumps(results))
            print(k, init, np.round(100*np.mean(list(results.values()), 0), 2), perf_counter()-start)
        del train
    for init in args.init:
        scores = [v for k in range(FOLDS) for v in json.loads((target / f"{init}{k}.json").read_text()).values()]
        print(init, len(scores), np.round(np.mean(scores, 0)*100, 3))
    print("seconds", perf_counter()-start, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
