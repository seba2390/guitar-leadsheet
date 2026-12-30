import unittest

import torch
from torch import nn

from .. import device


class TestDevice(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "a Mac with an Apple chip")
    def test_metal_multiplies_as_the_processor_does(self):
        self.assertEqual(device.best_device(), "mps")
        torch.manual_seed(0)
        x = torch.randn(1, 400, 1024)
        for net in nn.Linear(1024, 3072), nn.MultiheadAttention(1024, 8, batch_first=True):
            nn.init.normal_(net.bias if isinstance(net, nn.Linear) else net.in_proj_bias, std=3)
            hear = (lambda net, x: net(x)) if isinstance(net, nn.Linear) else (lambda net, x: net(x, x, x, need_weights=False)[0])
            with torch.inference_mode():
                right = hear(net.eval(), x)
                got = hear(net.to("mps"), x.to("mps")).cpu()
            self.assertLess(float((right - got).abs().max()), 1e-2 * float(right.abs().max()))

    def test_there_is_room_for_the_largest_network(self):
        from unittest import mock
        for gigabytes, room in ((8, False), (16, True)):
            with mock.patch.object(device.os, "sysconf", {"SC_PAGE_SIZE": 2 ** 14, "SC_PHYS_PAGES": gigabytes * 2 ** 16}.get):
                self.assertEqual([device.roomy(x) for x in ("cpu", "mps", "cuda")], [False, room, True])

    def test_only_metal_is_changed(self):
        from unittest import mock
        import torch.nn.functional as F
        linear, fast = getattr(F.linear, "in_one_step", F.linear), torch.backends.mha.get_fastpath_enabled()
        try:
            with mock.patch.object(F, "linear", linear):
                device.add_apart(), device.add_apart()  # once is enough
                self.assertIs(F.linear.in_one_step, linear)
                x, w, b = torch.randn(3, 4), torch.randn(5, 4), torch.randn(5)
                self.assertTrue(torch.equal(F.linear(x, w, b), linear(x, w, b)))
        finally:
            torch.backends.mha.set_fastpath_enabled(fast)
