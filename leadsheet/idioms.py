"""What guitarists actually play: a prior over chord shapes.

Two sources:

* a hand-written dictionary of standard shapes: the open chords, the CAGED
  barre forms, power chords, and the common jazz shell / drop voicings;
* shape patterns counted in the GuitarSet takes of players 00-02 (the
  benchmark's tuning split; players 03-05 are kept out of it), stored in
  `data/shape_counts.json` by `bench/learn_shapes.py`.

Shapes are compared as patterns: open shapes by their exact frets, movable shapes
by their frets relative to the lowest fretted note (so every barre position of
an E-form chord is the same pattern).
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

# Exact open-position shapes, low E first ("x" = muted).
OPEN = """
x32010 x32310 x32000 x32030 332010 x32210 x3201x x30010
x02220 x02210 x02020 x02010 x02120 x02200 x02230 x02030 x02222 x02212 x0222x x0221x
320003 320033 320001 320002 320000 x20003 330003 3x0003 320013 3x000x 3x0033 300033
022100 022000 020100 020000 022030 022130 022200 021100 022xxx 024100 022102 020200 022010
xx0232 xx0231 xx0212 xx0211 xx0222 xx0230 xx0233 200232 x00232 xx0210 x00231 xx0202
xx3211 xx3210 x33210 x03211 1x3211
x21202 x2120x xx4432 x24432 x2423x
x0x2x0 0x2x0x xx0x3x
""".split()

# Movable patterns: frets relative to the lowest fretted note, "x" muted, never open.
MOVABLE = """
022100 022000 020100 020000 022130 021100 022200 020130 0221xx 0220xx
x02220 x02210 x02020 x02010 x02120 x02230 x02200 x02030 x02222 x0222x x0221x x0202x x0201x
x32010 x3201x x32310 xx3201
xx0232 xx0231 xx0212 xx0211 xx0222
022xxx 02xxxx x022xx x02xxx xx022x 0220xx 2xx0xx
0x00xx 0x01xx 0x11xx 1x110x 0x000x 0x010x 0x110x 0x001x 1x11xx
x0x01x x0x11x x0x00x x0x010 x0x110 x0x000 x1x02x
x1011x x10111 x02121 x20232 x2023x x1012x x1010x x0101x x2122x x1021x x2010x x10110
xx0111 xx0122 xx1111 xx0121 xx1101 xx1011 xx2101 xx0011 xx1112 xx2132 xx0132
1x0121 2x2210 1x1100
""".split()


def _parse(s):
    return tuple(-1 if c == "x" else int(c) for c in s)


def pattern_key(frets):
    """('o', exact frets) for shapes with open strings in first position,
    ('m', relative frets) for movable ones; None for open strings up the neck."""
    fr = [f for f in frets if f is not None and f > 0]
    lo = min(fr) if fr else 0
    has_open = any(f == 0 for f in frets if f is not None)
    if has_open:
        if lo > 5:
            return None
        return ("o", tuple(-1 if f is None else int(f) for f in frets))
    return ("m", tuple(-1 if f is None else int(f) - lo for f in frets))


@lru_cache(maxsize=1)
def dictionary():
    keys = {("o", _parse(s)) for s in OPEN}
    keys |= {("m", _parse(s)) for s in MOVABLE}
    return keys


@lru_cache(maxsize=1)
def learned():
    path = Path(__file__).with_name("data") / "shape_counts.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {(k[0], tuple(k[1])): v for k, v in raw}


def bonus(frets_array, w_dict=0.5, w_learn=0.6):
    """Prior bonus per library shape (frets_array: (S, 6), -1 muted)."""
    d, L = dictionary(), learned()
    top = max(L.values()) if L else 1
    out = np.zeros(len(frets_array), np.float32)
    for i, row in enumerate(frets_array):
        key = pattern_key([None if x < 0 else int(x) for x in row])
        if key is None:
            continue
        b = 0.0
        if key in d:
            b += w_dict
        c = L.get(key)
        if c:
            b += w_learn * np.log1p(c) / np.log1p(top)
        out[i] = b
    return out
