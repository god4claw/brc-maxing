import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from training import fit_lora
from training.tablet_holdout import split
from training.tablet_parts import guided
from types import SimpleNamespace
import numpy as np
import torch

from training.condition_metrics import changes, evaluate
from training.condition_study import signature, variant


class StyleTests(unittest.TestCase):
    def test_all_sessions_exclude_the_word_and_gallery(self):
        rows = [
            (rec, w, np.zeros((90, 3)))
            for rec in [1, 2, 3]
            for w in ["тут", "дам", "Тут"]
        ]
        fit = split(rows, "тут")
        self.assertEqual([w for _, w, _ in fit], ["дам", "дам"])
        self.assertIs(fit[-1][0], rows[7][2])

    def test_angle_ignores_lift(self):
        line = np.zeros((80, 3), dtype="f")
        line[1:40, 0] = 0.1
        line[39, 2] = 1
        line[41:, 1] = 0.1
        original = signature(line)
        line[40, :2] = [4, -1]
        np.testing.assert_allclose(signature(line), original, atol=1e-6)
        self.assertAlmostEqual(original.sum(), 1)
        self.assertEqual((original > 1e-6).sum(), 4)

    def test_source_domain_and_bias_unchanged(self):
        net = SimpleNamespace(semb_proj=torch.nn.Linear(3, 5))
        model = SimpleNamespace(net=net)
        base = dict(semb=torch.ones(1, 3), delta=torch.ones(1, 5))
        state = variant("gain1.5", model, base, [])
        expected = net.semb_proj(base["semb"] * 1.5) + base["delta"]
        torch.testing.assert_close(
            net.semb_proj(base["semb"]) + state["delta"], expected
        )
        torch.testing.assert_close(base["delta"], torch.ones(1, 5))

    def test_preview_guard_and_equivalence(self):
        net = SimpleNamespace(semb_proj=torch.nn.Linear(3, 5))
        model = SimpleNamespace(net=net)
        base = dict(
            semb=torch.ones(1, 3), delta=torch.ones(1, 5), keys=torch.ones(1, 32, 256)
        )
        expected = variant("joint", model, base, [])
        torch.testing.assert_close(fit_lora.accentuate(model, base), expected)
        torch.testing.assert_close(base["keys"], torch.ones(1, 32, 256))
        ref = dict(cer=0.1, errors=[0.2, 0], cosine=0.6, outline=0.2)
        improved = dict(cer=0.1, errors=[0.2, 0], cosine=0.8, outline=0.15)
        worse = dict(improved, errors=[0, 0.2])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("app.styles.load_adapter"),
            patch("app.ink.pen_model", return_value=model),
            patch.object(fit_lora, "evaluate", side_effect=[ref, improved, ref, worse]),
        ):
            with self.assertRaises(ValueError):
                fit_lora.preview_prompt(base, [], Path(tmp), compare=True)
            for name in ["contrast", "base"]:
                path, report = fit_lora.preview_prompt(
                    base, [1, 2], Path(tmp), compare=True
                )
                self.assertEqual(path.stem, name)
                self.assertEqual(report["dev"], 2)

    def test_guidance_cannot_rescue_wrong_reading_by_shape(self):
        target = np.array([[0, 0, 0], [1, 1, 1]], dtype="f")
        other = np.array([[0, 0, 0], [0, 1, 1]], dtype="f")
        writer = SimpleNamespace(
            sample=lambda _: (other, 0, dict(lines=[target], cer=[0.5])),
            profile=SimpleNamespace(distance=lambda _: 0),
        )
        self.assertIs(guided(writer, "им", target)[0], other)

    def test_real_vs_wrong_and_missing(self):
        items = []
        for i in range(2):

            def point(n):
                vals = [float(n), float(1 - n)]
                return dict(emb=vals, signature=vals)

            items.append(dict(reference=str(i), bank=[point(i)], real=[point(i)]))
            for method, n in [("prompt", i), ("other", 1 - i)]:
                items.append(
                    dict(
                        group=str(i),
                        method=method,
                        seed=1,
                        extra=0,
                        values=[dict(**point(n), word="пример", cer=0, seconds=0.1)],
                    )
                )
        with self.assertRaises(ValueError):
            evaluate(items[:-1])
        result = changes(evaluate(items))
        self.assertAlmostEqual(result["real"]["turn_margin"], 1.0)
        self.assertAlmostEqual(
            result["methods"]["other"]["delta"]["turn_margin"]["change"], -2.0
        )
