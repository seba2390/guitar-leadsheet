import unittest

import numpy as np

try:
    import torch  # noqa: F401
    from . import fingering
except ImportError:
    fingering = None


def note(start, pitch, length=0.4):
    return {"start": start, "end": start + length, "pitch": pitch}


@unittest.skipIf(fingering is None, "needs PyTorch")
class Fingering(unittest.TestCase):
    def test_reads_stroke_by_stroke_from_the_lowest_note(self):
        starts, pitches = np.array([1.0, 0.01, 0.0, 0.02]), np.array([50, 47, 52, 40])
        order = fingering.in_order(starts, pitches)
        self.assertEqual([int(p) for p in pitches[order]], [40, 47, 52, 50])
        whole, real = fingering.inputs(np.array([0.0, 0.0, 0.0, 1.0]), pitches[order], np.full(4, 0.4))
        self.assertEqual(whole[:, 1].tolist(), [0, 1, 2, 0])  # the place in the stroke
        self.assertEqual(whole[:, 2].tolist(), [3, 3, 3, 1])  # how many notes it has
        self.assertAlmostEqual(float(real[3, 0]), np.log1p(10), places=5)

    def test_costs_come_in_the_order_of_the_notes(self):
        net = fingering.build().eval()
        notes = [note(1, 40), note(0, 86), note(0.5, 64)]
        costs = fingering.string_costs(notes, net)
        self.assertEqual(costs.shape, (3, 6))
        self.assertEqual(int(costs[0].argmin()), 0)  # low E is on one string only
        self.assertTrue((costs[0, 1:] == fingering.UNLIKELY).all())
        self.assertEqual(int(costs[1].argmin()), 5)  # and so is the highest D
        self.assertTrue((costs[2] < fingering.UNLIKELY).sum() >= 5)

    def test_no_notes(self):
        self.assertEqual(fingering.string_costs([], fingering.build()).shape, (0, 6))


if __name__ == "__main__":
    unittest.main()
