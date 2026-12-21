import unittest

import torch

from copy_task import CLASSES, SLOTS, Copier, make_batch


class CopyTests(unittest.TestCase):
    def test_query_has_no_labels(self):
        x, slots, target = make_batch(128, 4, torch.Generator().manual_seed(7))
        torch.testing.assert_close(x[:, :SLOTS], target)
        self.assertTrue((x[:, SLOTS:-SLOTS] == CLASSES).all())
        self.assertTrue((x[:, -SLOTS:] == CLASSES + 1).all())
        torch.testing.assert_close(slots[:SLOTS], slots[-SLOTS:])

    def test_copy_gradients(self):
        x, slots, _ = make_batch(67, 2, torch.Generator().manual_seed(8))
        for method in ("softmax", "linear"):
            model = Copier()
            y = model(x, slots, method)
            self.assertEqual(y.shape, (2, SLOTS, CLASSES))
            y.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
