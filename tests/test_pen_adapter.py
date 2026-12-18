import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from app import adapters, script, styles
from training import fit_lora


class AdapterTests(unittest.TestCase):
    def test_training_shares_only_the_frozen_weights(self):
        source = nn.Sequential(nn.GRU(3, 5, batch_first=True), nn.Linear(5, 3))
        source.register_buffer("counter", torch.tensor(0))
        original = {k: v.clone() for k, v in source.state_dict().items()}
        local = fit_lora.frozen_backbone(source)
        self.assertTrue(source.training)
        self.assertFalse(local.training)
        local.counter.add_(1)
        for a, b in zip(source.parameters(), local.parameters()):
            self.assertIsNot(a, b)
            self.assertEqual(a.data_ptr(), b.data_ptr())
            self.assertTrue(a.requires_grad)
            self.assertFalse(b.requires_grad)
        local[1] = adapters.PenProjection(local[1], 2)
        opt = torch.optim.AdamW([local[1].up, local[1].down])
        x = torch.randn(1, 8, 3)
        h, _ = local[0](x)
        local[1](h).square().mean().backward()
        opt.step()
        self.assertTrue(local[1].up.any())
        for name, value in source.state_dict().items():
            self.assertTrue(torch.equal(original[name], value))
        self.assertTrue(all(p.grad is None for p in source.parameters()))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        net = nn.Module()
        net.gout = nn.Linear(1024, 384).requires_grad_(False)
        self.model = SimpleNamespace(kind="site", net=net)
        self.branch = adapters.PenProjection(net.gout, 4)

    def test_merge_matches_training_and_is_private(self):
        base = self.model.net.gout
        x = torch.randn(2, 1024)
        torch.testing.assert_close(base(x), self.branch(x))
        self.branch(x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(self.branch.up.grad.norm(), 0)
        first = adapters.adapted(self.model, self.branch.export())
        with torch.no_grad():
            self.branch.up.normal_(std=0.03)
        local = adapters.adapted(self.model, self.branch.export())
        torch.testing.assert_close(local.net.gout(x), self.branch(x))
        self.assertIs(self.model.net.gout, base)
        self.assertFalse(torch.equal(local.net.gout.weight, base.weight))
        torch.testing.assert_close(first.net.gout(x), base(x))

    def test_bad_checkpoint_is_rejected(self):
        bundle = self.branch.export()
        for change in (
            dict(version=2),
            dict(backbone="old"),
            dict(up=torch.zeros(1, 1)),
            dict(down=torch.full((4, 1024), torch.nan)),
        ):
            with self.assertRaises(ValueError):
                adapters.adapted(self.model, {**bundle, **change})

    def test_draft_is_excluded_and_alignment_survives_reordering(self):
        np.savez(
            self.root / "lines.npz", **{"0": np.ones((4, 3)), "1": np.zeros((4, 3))}
        )
        rows = [
            dict(image="row-01.png", label="пример", split="fit"),
            dict(image="row-00.png", label="текст", split="review"),
        ]
        (self.root / "lines.json").write_text(json.dumps(rows))
        fit = fit_lora.reviewed(self.root)
        self.assertEqual(len(fit), 1)
        self.assertFalse(fit[0][0].any())
        self.assertFalse(fit_lora.reviewed(self.root, "dev"))

    def test_failed_validation_keeps_the_conditioning_only(self):
        state = {k: torch.ones(shape) for k, shape in styles.SHAPES.items()}
        state["count"] = torch.tensor(3.0)
        state["pen_lora"] = self.branch.export()
        state["pen_lora"]["up"].fill_(0.01)
        with patch.object(
            fit_lora,
            "evaluate",
            side_effect=[dict(cer=0, cosine=0.4), dict(cer=0.01, cosine=0.6)],
        ):
            path, report = fit_lora.select_profile(state, [None], self.root)
        self.assertEqual(report["selected"], "prompt")
        st = styles.load_adapter(path)
        self.assertFalse(st.pen_lora["up"].any())
        self.assertTrue(state["pen_lora"]["up"].any())
        self.assertFalse(
            fit_lora.improves(dict(cer=0, cosine=0.6), dict(cer=0, cosine=0.5))
        )
        self.assertTrue(
            fit_lora.improves(dict(cer=0, cosine=0.6), dict(cer=0, cosine=0.7))
        )

    def test_reference_cache_is_scoped_to_one_comparison(self):
        state = {k: torch.ones(shape) for k, shape in styles.SHAPES.items()}
        state["count"] = torch.tensor(3.0)
        state["pen_lora"] = self.branch.export()
        line = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
        calls = []

        def embed(q):
            calls.append(q is line)
            return torch.tensor([1.0])

        with patch("app.pen.Writer") as writer:
            writer.return_value.model._embed.side_effect = embed
            writer.return_value.sample.return_value = (line.copy(), 0, {})
            for _ in range(2):
                updates = []
                fit_lora.select_profile(
                    state, [(line, "тест", None)], self.root,
                    compare_scan=True, progress=updates.append,
                )
                self.assertEqual(len(updates), 3)
                self.assertIn("3 из 3", updates[-1])
        self.assertEqual(calls.count(True), 2)
        self.assertEqual(calls.count(False), 6)

    def test_bridge_follows_both_tangents_and_preserves_endpoints(self):
        a = np.array([[-0.1, 0.1], [0.0, 0.0]])
        b = np.array([[0.3, -0.25], [0.4, -0.23]])
        p = script.flowing_bridge(a, b[0], b)
        np.testing.assert_allclose(p[[0, -1]], [a[-1], b[0]])
        for v, w in [(a[1] - a[0], p[1] - p[0]), (b[1] - b[0], p[-1] - p[-2])]:
            self.assertGreater(v @ w / np.linalg.norm(v) / np.linalg.norm(w), 0.97)
        self.assertTrue(np.isfinite(script.flowing_bridge(a, a[-1])).all())
