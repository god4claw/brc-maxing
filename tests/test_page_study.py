import unittest
from unittest.mock import patch
import numpy as np
import torch

from app import writers
from training.context_adapter import ContextProjection, CharacterBank
from training.page_study import choose, partition
from training.vector_ink import lines, read_svg, svg


class PageTest(unittest.TestCase):
    def test_partition(self):
        data = {
            f"p{p}_{i}": np.full((88, 3), p * 10 + i, dtype="f")
            for p in range(5)
            for i in range(8)
        }
        data["p5_0"] = data["p0_0"].copy()
        pages, hold = partition(data)
        self.assertEqual(len(pages), 4)
        self.assertEqual({k.split("_")[0] for k, q in hold}, {"p4"})
        parts = choose(pages, lambda q: "условие" + str(q[0, 0]))
        self.assertEqual(len(parts["one"]), len(parts["balanced"]))
        for key, n in [("one", 1), ("balanced", 4), ("prompt", 4)]:
            tags = {k.split("_")[0] for k, _, _ in parts[key]}
            self.assertEqual(len(tags), n)
            self.assertNotIn("p4", tags)
        self.assertFalse(choose(pages, lambda q: "точка"))
        self.assertFalse(
            partition({k: v for k, v in data.items() if not k.startswith("p4")})[0]
        )

    def test_context_projection_starts_as_identity(self):
        base = torch.nn.Linear(32, 12).requires_grad_(False)
        context = ContextProjection(base)
        x = torch.randn(1, 17, 32)
        torch.testing.assert_close(context(x), base(x))
        context(x).sum().backward()
        self.assertIsNone(base.weight.grad)
        self.assertGreater(context.residual[-1].weight.grad.abs().max().item(), 0)

    def test_content_keys(self):
        class Fake:
            def reference(self, q, w):
                return {"keys": torch.arange(7.0).reshape(1, 7, 1), "semb": None}

            def _durations(self, w, s):
                return [2, 2, 2]

        bank = CharacterBank(Fake(), [(None, "лес", None)])
        keys = torch.zeros(1, 2, 1)
        self.assertEqual(bank.keys("е", keys).flatten().tolist(), [0, 0, 3, 4])
        torch.testing.assert_close(bank.keys("я", keys), keys)

    def test_pen_lifts(self):
        q = np.array([[0, 0, 0], [1, 1, 1], [-1, 0, 0], [1, -1, 1]], dtype="f")
        a = read_svg(svg(q).encode())
        self.assertEqual(len(a), len(lines(q)))
        np.testing.assert_allclose(np.concatenate(a) / 2000, q[:, :2].cumsum(0))
        c = read_svg(
            b'<svg fill="none"><path d="M1 1 q1 1 4 0 m2 0 C8 0 8 3 9 2"/></svg>'
        )
        self.assertEqual(list(map(len, c)), [25, 25])
        for bad in [
            b'<path d="M0 0L1 1"/>',
            b'<g transform="scale(2)"/>',
            b"<script/>",
            b'<path fill="none" d="L1 2"/>',
            b'<path fill="none" d="M1e999 0"/>',
        ]:
            with self.assertRaises(ValueError):
                read_svg(b"<svg>" + bad + b"</svg>")

    def test_page_minimum_excludes_holdout(self):
        q = np.array([[i, 50 + 25 * np.sin(0.10 * i)] for i in range(201)])
        data = [
            writers.Line(
                label="слово" + "а" * i,
                trace=writers.tablet_trace([(q * [1 + i * 0.01, 1]).tolist()]).tolist(),
                page_id=str(i % 3 if i < 6 else 3) * 64,
            )
            for i in range(7)
        ]
        with (
            patch("app.writers.styles.MODELS", {}),
            patch("app.writers.prepare", return_value=([0] * 5, [0] * 2, False)),
        ):
            from unittest.mock import MagicMock

            connect = MagicMock()
            connect.return_value.__enter__.return_value.execute.return_value.fetchone.return_value = None
            with self.assertRaisesRegex(ValueError, "четырёх"):
                writers.build(
                    connect,
                    writers.Enrollment(name="новый", lines=data, four_pages=True),
                    lambda s: None,
                )
