import unittest
import torch

from attention import chunked_kernel, dense_kernel, prefill, recurrent, step


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.inputs = [torch.randn(2, 3, 17, d, dtype=torch.float64, requires_grad=True)
                       for d in (8, 8, 5)]

    def test_output_and_gradients(self):
        a, b = [fn(*self.inputs) for fn in (dense_kernel, recurrent)]
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
        for x, y in zip(*(torch.autograd.grad(t.square().sum(), self.inputs) for t in (a, b))):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=1e-12)

    def test_future_is_masked(self):
        changed = [x.detach().clone() for x in self.inputs]
        for x in changed:
            x[:, :, 7:] += 10
        for fn in (dense_kernel, recurrent):
            torch.testing.assert_close(fn(*self.inputs)[:, :, :7], fn(*changed)[:, :, :7],
                                       rtol=0, atol=0)

    def test_prefill(self):
        q, k, v = self.inputs
        state = prefill(k[:, :, :-1], v[:, :, :-1])
        out, new = step(q[:, :, -1:], k[:, :, -1:], v[:, :, -1:], state)
        torch.testing.assert_close(out, dense_kernel(q, k, v)[:, :, -1:])
        self.assertEqual([x.shape for x in state], [x.shape for x in new])

    def test_zero_features(self):
        x = torch.full((1, 1, 1, 3), -1000.)
        torch.testing.assert_close(recurrent(x, x, x), torch.zeros_like(x))

    def test_step_rejects_multiple_positions(self):
        with self.assertRaises(ValueError):
            step(*self.inputs)


    def test_chunk_gradients_and_padding(self):
        upstream = torch.randn(2, 3, 17, 5, dtype=torch.float64)
        expected = dense_kernel(*self.inputs)
        gradients = torch.autograd.grad(expected, self.inputs, upstream)
        for size in (1, 4, 8, 17, 32):
            with self.subTest(size=size):
                actual = chunked_kernel(*self.inputs, chunk_size=size)
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                for a, b in zip(torch.autograd.grad(actual, self.inputs, upstream), gradients):
                    torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_chunk_causality(self):
        expected = chunked_kernel(*self.inputs, chunk_size=4)
        for prefix in (3, 4, 5, 16):
            changed = [x.detach().clone() for x in self.inputs]
            for x in changed:
                x[:, :, prefix:] += 10
            actual = chunked_kernel(*changed, chunk_size=4)
            torch.testing.assert_close(expected[:, :, :prefix], actual[:, :, :prefix],
                                       atol=0, rtol=0)

    def test_chunk_rejects_empty_sequence(self):
        empty = [x[..., :0, :] for x in self.inputs]
        with self.assertRaisesRegex(ValueError, "空序列"):
            chunked_kernel(*empty)

    def test_invalid_chunk(self):
        with self.assertRaises(ValueError):
            chunked_kernel(*self.inputs, chunk_size=0)


class ModelTests(unittest.TestCase):
    def test_model_equivalence_and_causality(self):
        from train import Model, T

        torch.manual_seed(42)
        model = Model(65).eval()
        tokens = torch.randint(65, (2, T))
        with torch.no_grad():
            expected = model(tokens, "kernel")
            for method in ("recurrent", "chunked"):
                actual = model(tokens, method)
                torch.testing.assert_close(expected, actual, atol=1e-5, rtol=1e-5)
            changed = tokens.clone()
            changed[:, 32:] = (changed[:, 32:] + 1) % 65
            for method in ("softmax", "kernel", "recurrent", "chunked"):
                torch.testing.assert_close(model(tokens, method)[:, :32],
                                           model(changed, method)[:, :32], rtol=0, atol=0)
