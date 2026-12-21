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


class TimingTests(unittest.TestCase):
    def test_pair_before_aggregation(self):
        from stability import LENGTHS, summarize

        runs = [[dict(history=n, softmax=[a]*3, linear=[b]*3) for n in LENGTHS]
                for a, b in ((2, 1), (3, 6), (20, 4))]
        runs[1].reverse()
        for row in summarize(runs):
            self.assertEqual(row["ratio_quartiles"], [1.25, 2, 3.5])
            self.assertEqual(row["linear_wins"], 2)


class TrainingControlTests(unittest.TestCase):
    def test_paired_training(self):
        from noise_task import training_batch
        clean = torch.Generator().manual_seed(123)
        noisy = torch.Generator().manual_seed(123)
        noise = torch.Generator().manual_seed(765)
        for length in (32, 128, 512)*2:
            x, slots, labels = training_batch(length, clean, None)
            y, other_slots, other_labels = training_batch(length, noisy, noise)
            torch.testing.assert_close(slots, other_slots)
            torch.testing.assert_close(labels, other_labels)
            torch.testing.assert_close(x[:, :SLOTS], y[:, :SLOTS])
            torch.testing.assert_close(x[:, -SLOTS:], y[:, -SLOTS:])
            self.assertTrue((x[:, SLOTS:-SLOTS] == CLASSES).all())
            self.assertTrue((y[:, SLOTS:-SLOTS] < CLASSES).all())
