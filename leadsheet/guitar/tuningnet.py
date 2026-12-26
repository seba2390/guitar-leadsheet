"""Finds the guitar's tuning by listening, and by trying every tuning on.

New bundles use whole-recording pitch profiles (see resonance). Older
bundles used three networks (models/tuningnet has how they learned):

* `LowNet` looks at the raw spectrum of the guitar, of what is left without the bass, and of the bass, and says of every pitch
  whether the guitar plays it. The lowest notes tell a tuning best, and are most often the bass's;
* `Ear` hears one note's overtones and says on which string and fret it sounds, whatever that string is tuned to;
* `Judge` reads a passage under one tuning after another: on which fret of each string would each note lie, and what did the ear
  hear there? It says how much that looks and sounds like a guitar.

What they say is weighed with what `tuningfinder` finds from the notes alone, with the tones the song has, counted from each tuning's
lowest string, and with how usual each tuning is."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .. import DATA
from ..device import anywhere
from ..sound.separate import LOW_RATE
from . import overtones, stringnet, tuningfinder
from .tuning import STANDARD, Guitar

WEIGHTS = DATA / "tuningnet.pt"
LEAST = 0.15            # notes less sure than this are left out: nearly all of them are wrong
LENGTH = 384            # notes in a passage

# every way a guitar may be tuned that is considered: those of tuningfinder, and rarer ones, as semitones from standard
RARE = {"open C": (-4, -2, -2, 0, 1, 0), "C G D G B E": (-4, -2, 0, 0, 0, 0), "C G D G B D": (-4, -2, 0, 0, 0, -2),
        "open G minor": (-2, -2, 0, 0, -1, -2), "open D minor": (-2, 0, 0, -2, -2, -2), "low C": (-4, 0, 0, 0, 0, 0),
        "E A D G B D": (0, 0, 0, 0, 0, -2), "E A D G A D": (0, 0, 0, 0, -2, -2), "E G D G B E": (0, -2, 0, 0, 0, 0),
        "F A C G C E": (1, 0, -2, 0, 1, 0), "D A D G C E": (-2, 0, 0, 0, 1, 0), "D A D A C# E": (-2, 0, 0, 2, 2, 0),
        "all fourths": (0, 0, 0, 0, 1, 1), "Nashville": (12, 12, 12, 12, 0, 0)}
PLACES = range(-4, 4)   # where the rare ones are looked for
RARELY = 0.004          # how usual all of them are together
KNOWN = len(tuningfinder.GUITARS)
WAYS = np.array([g.open for _, _, g in tuningfinder.GUITARS] + [tuple(np.add(STANDARD, s) + by) for s in RARE.values() for by in PLACES])
_near = np.exp(-abs(np.array(PLACES)) / 1.5)
USUAL = np.log(np.concatenate([tuningfinder.USUAL * (1 - RARELY), np.tile(_near / _near.sum(), len(RARE)) * RARELY / len(RARE)]))
APART = (WAYS[KNOWN:, None] != WAYS[None, :KNOWN]).sum(2)


def finder(known):
    """What tuningfinder would say of all of WAYS: of a rare one, what it says of the most alike it knows, less how rare it is."""
    known = np.asarray(known)
    return np.r_[known, np.max(known - 1.5 * APART, 1) - 3]


# ---- the raw spectrum, and who plays the low notes

LOW, HIGH, PER = 22, 88, 3            # pitches, and lines to a semitone (the middle one is in tune)
HOP = 128                             # at LOW_RATE: 29 ms
STEP = HOP / LOW_RATE
OVERTONES = (-12, 0, 12, 19, 24, 28, 31)  # the octave below, the note, and its overtones, in semitones


def spectrum(sounds, faster=1.):
    """3 x lines x moments: how loud each line is in the guitar, what is left without the bass, and the bass, all at LOW_RATE.
    `faster`: how far above concert pitch the recording is. 1 is about the loudest, 0 is 80 dB below it."""
    import librosa
    first = 440 * 2 ** ((LOW - 69 - 1 / PER) / 12) * faster
    x = [np.abs(librosa.cqt(s, sr=LOW_RATE, hop_length=HOP, fmin=first, n_bins=(HIGH - LOW) * PER, bins_per_octave=12 * PER, filter_scale=.7, tuning=0.))
         for s in sounds]
    n = min(v.shape[1] for v in x)
    x = 20 * np.log10(np.maximum(np.stack([v[:, :n] for v in x]), 1e-7))
    return ((x - np.percentile(x, 99.9)) / 80 + 1).clip(0, 1.2).astype(np.float32)


class LowNet(nn.Module):
    """b x 3 x lines x moments -> b x 2 x pitches x moments: struck here, sounding here. It treats every pitch alike."""

    def __init__(self, width=48, drop=.2):
        super().__init__()
        self.first = nn.Conv2d(3 * len(OVERTONES), width, (7, 5), stride=(PER, 1), padding=(2, 2))
        self.more = nn.ModuleList(nn.Sequential(nn.GroupNorm(1, width), nn.GELU(), nn.Dropout2d(drop),
                                                nn.Conv2d(width, width, (3, 3), padding=(1, d), dilation=(1, d))) for d in (1, 2, 4, 8, 16))
        self.out = nn.Sequential(nn.GroupNorm(1, width), nn.GELU(), nn.Conv2d(width, 2, 1))

    def forward(self, x):
        lines, moved = x.shape[2], []
        for by in OVERTONES:
            s = by * PER
            moved.append(F.pad(x[:, :, max(s, 0):lines + min(s, 0)], (0, 0, max(-s, 0), max(s, 0))))
        x = self.first(torch.cat(moved, 1))
        for layer in self.more:
            x = x + layer(x)
        return self.out(x)

    @torch.no_grad()
    def hears(self, x, part=2048, beside=64):
        """2 x pitches x moments, as chances, of a whole song's spectrum"""
        x = torch.as_tensor(x).to(next(self.parameters()).device)[None]
        out = []
        for a in range(0, x.shape[-1], part):
            before = min(a, beside)
            out.append(torch.sigmoid(self(x[..., a - before:a + part + beside])[..., before:before + part].float()))
        return torch.cat(out, -1)[0].cpu().numpy()


def whose(heard, rows, faster=1.):
    """For each note, how surely the guitar strikes it, and sounds it, by `LowNet.hears`"""
    p = (rows[:, 2].astype(int) - LOW).clip(0, heard.shape[1] - 1)
    near = np.clip((rows[:, 0] / faster / STEP).astype(int)[:, None] + np.arange(-1, 9), 0, heard.shape[2] - 1)
    return np.stack([heard[0][p[:, None], near[:, :5]].max(1), heard[1][p[:, None], near[:, 2:]].mean(1)], 1)


# ---- one note's string and fret

FRETS = 20              # 0 is what rings with the capo on
FAR = 8                 # semitones an open string may be from standard tuning, capo included


def possible(pitch):
    """notes x 6 x FRETS: whether the string would be near enough to its usual pitch"""
    opens = pitch[:, None, None] - torch.arange(FRETS, device=pitch.device)
    return (opens - torch.tensor(STANDARD, device=pitch.device)[:, None]).abs() <= FAR


class Ear(nn.Module):
    def __init__(self, sound=True, channels=48, hidden=256, drop=0.25, told=True):
        """`told`: the pitch. Without it, what is said of a string and fret holds for a guitar in any tuning."""
        super().__init__()
        self.sound, self.told = sound, told
        if sound:
            def layer(a, b, stride):
                return [nn.Conv2d(a, b, 3, stride=stride, padding=1), nn.BatchNorm2d(b), nn.ReLU()]
            self.conv = nn.Sequential(*layer(9, channels, (1, 2)), *layer(channels, channels, (2, 1)),
                                      *layer(channels, 2 * channels, (1, 2)), nn.Conv2d(2 * channels, 16, 1), nn.ReLU())
            self.a = nn.Sequential(nn.Flatten(), nn.Dropout(drop), nn.Linear(16 * 12 * 6, hidden), nn.ReLU())
            self.m = nn.Sequential(nn.Flatten(), nn.Linear(3 * 48, 32), nn.ReLU())
        self.p = nn.Sequential(nn.Linear(stringnet.PITCHES + 61, 64), nn.ReLU())
        self.o = nn.Sequential(nn.Dropout(drop), nn.Linear(64 + (hidden + 32 if sound else 0), 128), nn.ReLU(), nn.Linear(128, 6 * FRETS))

    def forward(self, picture, envelope, overlap, near, midi):
        index = (midi - stringnet.LOWEST).clamp(0, stringnet.PITCHES - 1)
        x = self.p(torch.cat([torch.zeros(len(midi), stringnet.PITCHES, device=midi.device).scatter_(1, index[:, None], float(self.told)), near], 1))
        if self.sound:
            x = torch.cat([x, self.a(self.conv(torch.cat([picture, overlap[:, None]], 1))), self.m(envelope)], 1)
        x = self.o(x).view(-1, 6, FRETS)
        return x.masked_fill(~possible(midi), -1e4) if self.told else x

    @torch.no_grad()
    def says(self, notes, rows):
        """rows x 6 x FRETS logarithms"""
        self.eval()
        keys = ("P", "M", "O", "near")
        return torch.cat([torch.log_softmax(self(*(notes[k][i].float() for k in keys), notes["midi"][i]).flatten(1).float(), 1).clamp(min=-14).cpu()
                          for i in rows.split(2048)]).view(-1, 6, FRETS)


def beyond(said, usual):
    """what the ear says of these notes beyond what it says of most"""
    return ((np.maximum(said, -14) - usual) / 3).clip(-2, 2).astype(np.float32)


# ---- a passage under one tuning after another

SIGNS = 10              # of tuningfinder.signs and of LowNet: whose a note is


def about(rows, low, by_guitar):
    """What is told of each note besides where it lies: how sure and long it is, and whose. `low`: tuningfinder.signs of those
    it measures, zeros for the others; `by_guitar`: `whose`."""
    chance, by_guitar = rows[:, 3].clip(1e-3, 0.999), by_guitar.clip(1e-3, 0.999)
    return np.c_[np.log(chance / (1 - chance)) / 3, np.minimum(rows[:, 1] - rows[:, 0], 2), chance, low[:, :1] != 0, low[:, :SIGNS - 2] / 3,
                 np.log(by_guitar / (1 - by_guitar)) / 3].astype(np.float32)


def turned(x, angle):
    """x with each pair of numbers turned by an angle that grows with time, so that attention sees how far apart notes are"""
    a, b = x.chunk(2, -1)
    c, s = angle.cos(), angle.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1)


class Block(nn.Module):
    def __init__(self, width, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.n, self.m = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.o = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.f = nn.Sequential(nn.Linear(width, 3 * width), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * width, width), nn.Dropout(drop))

    def forward(self, x, angle, there):
        b, n, w = x.shape
        q, k, v = self.q(self.n(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(turned(q, angle).type_as(v), turned(k, angle).type_as(v), v, attn_mask=there,
                                           dropout_p=self.drop if self.training else 0.)
        x = x + self.o(y.transpose(1, 2).reshape(b, n, w))
        return x + self.f(self.m(x))


class Judge(nn.Module):
    """It never sees a tuning by name: only whether the hand could play this, whether the open strings ring where they should, and
    whether something sounds below the lowest one. A tuning it never practised is judged like any other."""

    def __init__(self, width=192, layers=4, heads=None, drop=0.1, sound=True):
        super().__init__()
        if heads is None:
            heads = max(1, width // 32)
        if heads < 1 or width % (2 * heads):
            raise ValueError("Each attention head needs an even number of channels for rotary positions")
        self.sound = sound
        self.fret = nn.Embedding(6 * (FRETS + 2), width)          # too low for the string, each fret, too high
        self.hear = nn.Linear(6 * 3, width, bias=False)           # what the ear says of the place, and of the open string
        self.note = nn.Linear(4 + SIGNS + 1, width)
        self.blocks = nn.ModuleList(Block(width, heads, drop) for _ in range(layers))
        self.n = nn.LayerNorm(width)
        self.weigh, self.says, self.string = nn.Linear(width, 1), nn.Linear(width, 1), nn.Linear(width, 7)
        self.register_buffer("turns", 2 * torch.pi / torch.logspace(-1, 2, width // heads // 2))  # from 0.1 to 100 seconds

    def forward(self, time, pitch, note, ear, there, opens):
        """time, pitch: b x n; note: b x n x (4 + SIGNS); ear: b x n x 6 x FRETS, zero where nothing was heard; there: b x n;
        opens: b x k x 6. Gives b x k, how much it looks like each, and b x k x n x 7, the string (6: not the guitar's)."""
        b, n = pitch.shape
        k = opens.shape[1]
        fret = pitch[:, None, :, None] - opens[:, :, None]                       # b k n 6
        place = (fret + 1).clamp(0, FRETS + 1)
        x = self.fret(place + torch.arange(6, device=place.device) * (FRETS + 2)).sum(3)
        on = (fret >= 0) & (fret < FRETS)
        heard = ear[:, None].expand(b, k, n, 6, FRETS).gather(4, fret.clamp(0, FRETS - 1)[..., None])[..., 0] * on
        parts = torch.cat((heard, heard * (fret == 0), on.type_as(heard)), 3)
        silent = (ear.abs().sum((2, 3)) == 0).type_as(note)[..., None]
        x = x + self.hear(parts.type_as(note)) * self.sound + self.note(torch.cat((note, silent), 2))[:, None]
        x = x.flatten(0, 1)
        angle = (time[..., None] * self.turns)[:, None, None].expand(b, k, 1, n, -1).flatten(0, 1)
        mask = there[:, None, None, None].expand(b, k, 1, 1, n).flatten(0, 1)
        for block in self.blocks:
            x = block(x, angle, mask)
        x = self.n(x).float().view(b, k, n, -1)
        weigh = torch.softmax(self.weigh(x)[..., 0].masked_fill(~there[:, None], -1e4), -1)
        return (weigh * self.says(x)[..., 0]).sum(-1), self.string(x)


@torch.no_grad()
def judged(net, time, pitch, note, ear, ways):
    """passages x ways: how much each passage of a song looks like each tuning"""
    where, out = next(net.parameters()).device, []
    for a in range(0, max(len(pitch) - LENGTH // 3, 1), LENGTH):
        t, p, n, e = (torch.from_numpy(np.asarray(v[a:a + LENGTH])).to(where)[None] for v in (time - time[a], pitch, note, ear))
        there = torch.ones(1, len(p[0]), dtype=torch.bool, device=where)
        with torch.autocast(where.type, torch.bfloat16, enabled=where.type == "cuda"):
            out.append(torch.cat([net(t.float(), p, n.float(), e.float(), there, some[None])[0][0]
                                  for some in torch.from_numpy(np.asarray(ways)).to(where).split(64)]).float().cpu().numpy())
    return np.array(out)


# ---- a whole song

SHORTLIST = 80          # tunings that the judge is asked about, those that everything else finds likeliest
CLUES = {"chroma": 14, "low": 36}   # what else counts, and how many numbers it has for each tuning
_PITCH = np.arange(LOW, HIGH)


def by_pitch(values, pitches):
    """values of the pitches LOW to HIGH at any pitches, 0 outside"""
    i = np.asarray(pitches) - LOW
    return np.where((i >= 0) & (i < len(_PITCH)), values[np.clip(i, 0, len(_PITCH) - 1)], 0.)


def chroma(x):
    """WAYS x 14: the twelve notes of the guitar's spectrum, octaves folded, counted from each tuning's lowest string; and how
    loud the notes of the open strings are"""
    lines, c = x.reshape(3, len(_PITCH), PER, -1)[0, :, 1], np.zeros(12)
    np.add.at(c, _PITCH % 12, (10 ** (lines * 2)).mean(1))
    c = c / c.sum() * 12
    return np.array([[*c[(o[0] + np.arange(12)) % 12], c[o % 12].mean(), c[sorted(set((o % 12).tolist()))].mean()] for o in WAYS])


def low_notes(heard):
    """tunings x numbers, from what the low-note network hears: how loud the lowest string and what lies below it are"""
    out = []
    for kind in (0, 1):
        for power in (1, 2, 4):
            h = np.log1p(3000 * (heard[kind].astype(np.float32) ** power).mean(1))
            at = lambda k: by_pitch(h, WAYS[:, 0] + k)
            under = np.max([at(-k) for k in (1, 2, 3, 4, 5)], 0)
            out += [at(0), under, at(0) - under, at(2) - at(0), at(1), by_pitch(h - np.convolve(h, np.ones(7) / 7, "same"), WAYS).mean(1)]
    return np.stack(out, 1)


@lru_cache(maxsize=2)
def load(path=WEIGHTS):
    """A vector for whole-song profiles, or the legacy listeners and their counts."""
    kept = torch.load(path, map_location="cpu", weights_only=True)
    if "resonance" in kept:
        return kept["resonance"].numpy()

    def net(made, state):
        made.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
        return made.eval()
    listeners = [(net(LowNet(), one["low"]), net(Ear(told=False), one["ear"]), one["usual"].numpy(), net(Judge(*kept["size"]), one["judge"]))
                 for one in kept["listeners"]]
    return listeners, {k: v.numpy() for k, v in kept["counts"].items()}


@torch.no_grad()
def judge(rows, low, heard, x, faster, base, trained, where="cpu"):
    """How likely each of WAYS is, as logarithms not yet adding up to one. `rows`, `low`: of `tuningfinder.table` and `signs`; `heard`:
    `stringnet.pictures` of the notes; `x`: `spectrum`; `base`: what `tuningfinder` finds."""
    listeners, counts = trained
    pitch, use = rows[:, 2].astype(int), rows[:, 3] > LEAST
    lows, judges = [], []
    clips = {k: torch.from_numpy(np.asarray(heard[k])).to(where) for k in stringnet.CLIPS}
    clips["midi"] = torch.from_numpy(pitch).to(where)
    for hears, _, _, _ in listeners:
        lows.append(hears.to(where).hears(x))
    out = finder(base) + counts["usual"] * USUAL + chroma(x) @ counts["chroma"] + np.mean([low_notes(h) for h in lows], 0) @ counts["low"]
    some = np.argsort(-out)[:SHORTLIST]
    for (_, ear, usual, net), lowest in zip(listeners, lows):
        said = beyond(ear.to(where).says(clips, torch.arange(len(pitch), device=where)).numpy(), usual)
        note = about(rows[use], low[use], whose(lowest, rows, faster)[use])
        judges.append(judged(net.to(where), rows[use, 0].astype(np.float32), pitch[use], note, said[use], WAYS[some]).mean(0))
    result = np.full(len(WAYS), -np.inf)
    result[some] = out[some] + np.mean(judges, 0) * counts["judge"]
    return result


def guitar(k):
    """The k-th of WAYS"""
    if k < KNOWN:
        return tuningfinder.GUITARS[k][2]
    return Guitar(tuple(int(p) for p in WAYS[k]), max(PLACES[(k - KNOWN) % len(PLACES)], 0))


def find(notes, low, alone, sound, path=None, finder_path=None, tuned=None, capo=None, device=None, cache=None):
    """The Guitar, as `tuningfinder.find`, by listening. `alone`: the guitar's own recording as it was separated; `sound`: the
    same at concert pitch. Without a band around the guitar, or with few notes, `tuningfinder` decides."""
    import soundfile as sf
    from scipy.signal import resample_poly
    some = tuningfinder.possible(tuned, capo)
    if low is None or alone is None or len(low[0]) <= tuningfinder.WINDOW + 1 or len(notes) < tuningfinder.FEW or not some or (tuned and capo is not None):
        return tuningfinder.find(notes, low, finder_path, tuned, capo)
    trained = load(path or WEIGHTS)
    if isinstance(trained, np.ndarray):  # missing frames, or a partial manual setting
        return tuningfinder.find(notes, low, finder_path, tuned, capo)
    rows = tuningfinder.table(sorted(notes, key=lambda n: (n["start"], n["pitch"])))
    loud = tuningfinder.loudness(rows, low)
    signs = np.zeros((len(rows), 11), np.float32)
    signs[tuningfinder.among(rows)] = tuningfinder.signs(rows, loud)
    base = np.log(tuningfinder.chances(rows, low, tuningfinder.load(finder_path or tuningfinder.WEIGHTS), loud) + 1e-12)
    side, bass, faster = low
    own, rate = sf.read(alone, dtype="float32", always_2d=True)
    x = spectrum((resample_poly(own.mean(1), LOW_RATE, rate), side, bass), faster)
    own, rate = sf.read(sound, dtype="float32", always_2d=True)
    if rate != overtones.RATE:
        raise ValueError(f"Expected {overtones.RATE} Hz, got {rate}")
    heard = stringnet.pictures(own.mean(1), rows[:, 0], rows[:, 1], rows[:, 2].astype(int), cache)
    says = anywhere(lambda where: judge(rows, signs, heard, x, faster, base, trained, where), device)
    if tuned is not None or capo is not None:  # among what the player's answer leaves
        which, usual, guitars = zip(*some)
        which = list(which)
        return guitars[int((says[which] - USUAL[which] + np.log(usual)).argmax())]
    return guitar(int(says.argmax()))
