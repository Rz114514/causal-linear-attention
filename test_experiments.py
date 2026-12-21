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


class FeatureMapTests(unittest.TestCase):
    def test_maps_against_prefix_reference(self):
        from attention import EPS, dense_kernel, phi
        from torch.nn import functional as F

        torch.manual_seed(17)
        q, k, v = torch.randn(3, 2, 2, 7, 4, dtype=torch.float64)
        for mapping in (phi, F.relu, F.softplus):
            expected = []
            for i in range(7):
                weights = (mapping(q[:, :, i:i+1]) * mapping(k[:, :, :i+1])).sum(-1, keepdim=True)
                expected.append((weights * v[:, :, :i+1]).sum(-2) / (weights.sum(-2) + EPS))
            torch.testing.assert_close(dense_kernel(q, k, v, mapping), torch.stack(expected, dim=-2))

    def test_zero_relu_and_model(self):
        from attention import dense_kernel
        from train import Model

        x = -torch.ones(1, 1, 4, 4)
        torch.testing.assert_close(dense_kernel(x, x, x, torch.relu), torch.zeros_like(x))
        model = Model(65)
        for method in ("relu", "softplus"):
            model.zero_grad(set_to_none=True)
            model(torch.arange(16).view(1, 16), method).square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


class DecoderTests(unittest.TestCase):
    def test_incremental_logits_and_storage(self):
        from generation import Decoder
        from train import Model, T

        torch.manual_seed(16)
        model = Model(65).eval()
        ids = torch.randint(65, (2, T))
        for method in ("softmax", "kernel"):
            decoder = Decoder(model, method)
            self.assertEqual(decoder.cache_bytes(), 0)
            logits = []
            for pos, token in enumerate(ids.T, 1):
                logits.append(decoder.advance(token))
                expected = 2 * (1024 * pos if method == "softmax" else 8704)
                self.assertEqual(decoder.cache_bytes(), expected)
            torch.testing.assert_close(torch.stack(logits, 1), model(ids, method),
                                       atol=1e-5, rtol=1e-5)
            with self.assertRaises(ValueError):
                decoder.advance(ids[:, 0])

    def test_greedy_matches_full_prefix(self):
        from generation import generate
        from train import Model, T

        torch.manual_seed(17)
        model = Model(65).eval()
        prompt = torch.arange(T - 5)
        for method in ("softmax", "kernel"):
            ids = prompt[None, :]
            for _ in range(5):
                token = model(ids, method)[:, -1].argmax(-1, keepdim=True)
                ids = torch.cat((ids, token), dim=1)
            torch.testing.assert_close(generate(model, method, prompt), ids[0, -5:])

class ProvenanceTests(unittest.TestCase):
    def test_untracked_source(self):
        import hashlib
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path
        from chunk_results import provenance

        if not shutil.which("git"):
            self.skipTest("未安装 Git")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                subprocess.check_call(["git", *args], cwd=root,
                                      creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            git("init", "-q")
            git("-c", "user.name=test", "-c", "user.email=test@example.org",
                "commit", "--allow-empty", "--no-gpg-sign", "-qm", "初始化")
            self.assertFalse(provenance(root)["dirty"])
            (root / "entry.py").write_bytes(b"pass")
            record = provenance(root)
            self.assertTrue(record["dirty"])
            self.assertEqual(record["untracked_python"], ["entry.py"])
            self.assertEqual(record["source_sha256"]["entry.py"], hashlib.sha256(b"pass").hexdigest())
            self.assertEqual(record["source_sha256_lf"], record["source_sha256"])
            expected = hashlib.sha256(b"a\nb\nc\n").hexdigest()
            for data in (b"a\nb\nc\n", b"a\r\nb\r\nc\r\n", b"a\rb\nc\r\n"):
                (root / "entry.py").write_bytes(data)
                record = provenance(root)
                self.assertEqual(record["source_sha256"]["entry.py"], hashlib.sha256(data).hexdigest())
                self.assertEqual(record["source_sha256_lf"]["entry.py"], expected)
                self.assertEqual(record["source_hash_policy"]["algorithm"], "SHA-256")

    def test_baseline_integrity(self):
        import tempfile
        from pathlib import Path
        from ablation import BASELINES, load_baseline

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.json"
            for seed in BASELINES:
                source = Path(__file__).parent / f"results/train_{seed}.json"
                path.write_bytes(source.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
                load_baseline(path, dict(seed=seed, torch="2.7.1+cpu"))
                with self.assertWarns(UserWarning):
                    load_baseline(path, dict(seed=seed, torch="2.7.1+cu128"))
                with self.assertRaises(ValueError):
                    load_baseline(path, dict(seed=seed, torch="other"))
                path.write_bytes(path.read_bytes() + b" ")
                with self.assertRaises(ValueError):
                    load_baseline(path, dict(seed=seed))
