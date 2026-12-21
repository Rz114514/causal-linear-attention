import unittest

import torch

from copy_task import CLASSES, SLOTS, make_batch
from noise_task import RATES, noise_plan, perturb


class NoiseTests(unittest.TestCase):
    def test_nested_noise(self):
        x, _, _ = make_batch(512, 16, torch.Generator().manual_seed(456))
        plan = noise_plan(x, torch.Generator().manual_seed(888))
        last = x
        for rate in RATES:
            y = perturb(x, plan, rate)
            mask = last != CLASSES
            self.assertTrue(torch.equal(last[mask], y[mask]))
            self.assertTrue(((x != y).sum(1) == (512 - 2*SLOTS)*rate//100).all())
            last = y
        self.assertTrue((last[:, SLOTS:-SLOTS] < CLASSES).all())

    def test_no_message_overlap(self):
        rng = torch.Generator().manual_seed(123)
        train = {tuple(x) for x in make_batch(32, 2400, rng)[2].tolist()}
        test = {tuple(x) for x in make_batch(32, 256, torch.Generator().manual_seed(456))[2].tolist()}
        self.assertEqual(len(test), 256)
        self.assertFalse(train & test)
