import unittest

import numpy as np

try:
    import madmom  # noqa: F401
    from leadsheet.rhythm import meter
except ImportError:
    meter = None

WALTZ = [(1 / 3, 0.6), (2 / 3, 0.6)]


def activations(bar, hits, n=40):
    """A beat tracker's output for n bars of `bar` seconds with these (place in the bar, strength)."""
    a = np.full((int(n * bar * 100) + 200, 2), 1e-3)
    for i in range(n):
        for place, strength in [(0, 0.8), *hits]:
            at = int(round((i + place) * bar * 100)) + 50
            for k, w in ((-1, 0.4), (0, 1), (1, 0.4)):
                a[at + k, int(place == 0)] = strength * w
    return a


@unittest.skipIf(meter is None, "needs madmom")
class Meter(unittest.TestCase):
    def test_time_signatures(self):
        eighths = [(1 / 6, 0.4), (5 / 6, 0.4)]
        for want, bpm, bar, hits in (
                ("3/4", 100, 1.8, WALTZ), ("3/4", 136, 1.32, WALTZ), ("3/4", 180, 1.0, WALTZ),
                ("3/4", 90, 2.0, WALTZ + [(1 / 6, 0.2), (1 / 2, 0.2), (5 / 6, 0.2)]),
                ("6/8", 67, 1.8, [(1 / 3, 0.45), (2 / 3, 0.45), (1 / 2, 0.7)] + eighths),
                ("4/4", 120, 2.0, [(k / 4, 0.6) for k in (1, 2, 3)]),
                ("5/4", 170, 1.76, [(k / 5, 0.6) for k in range(1, 5)]),
                ("7/4", 150, 2.8, [(k / 7, 0.6) for k in range(1, 7)])):
            with self.subTest(want=want, bpm=bpm):
                got = meter.track(activations(bar, hits), {})
                self.assertEqual(got["meter"], want)
                self.assertAlmostEqual(got["bpm"], bpm, delta=0.04 * bpm)


if __name__ == "__main__":
    unittest.main()
