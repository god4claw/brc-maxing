import copy
import unittest

import numpy as np
import torch

from app import calculations as calc, formulas, styles
from app.style_math import GeorgFormula


class CalculationTests(unittest.TestCase):
    def test_only_top_level_relations(self):
        for tex in [
            r"\sum_{k=1}^n a_k",
            r"\left[\frac{x=y}{z}\right)",
            r"\left.\frac{dy}{dx}\right|_{x=0}",
            r"\text{a=b}",
            r"(a=b)",
            r"[a=b]",
        ]:
            with self.subTest(tex=tex):
                self.assertEqual(
                    calc.terms("f=" + tex + r"\Rightarrow y=2"),
                    ["f", "=" + tex, r"\Rightarrow y", "=2"],
                )
        for tex in [
            r"\begin{matrix} x=y \end{matrix}",
            r"x\not=y",
            r"a=(b=c",
            r"y=\left(x=2",
        ]:
            self.assertEqual(calc.terms(tex), [tex])

    def test_last_safe_boundary_even_with_short_tail(self):
        self.assertEqual(
            calc.breaks(["a", "=b", r"\Rightarrow c", "=d"], [5, 4, 5, 4], 16),
            [r"a=b\Rightarrow c", "=d"],
        )
        self.assertEqual(
            calc.breaks(["a", "=b", "=c"], [8, 14, 3], 13), ["a", "=b", "=c"]
        )

    def test_integral_fits_and_carry_does_not_change_input(self):
        chain = r"y(x)=y(0)+\int_0^x y'(t)\,dt=\int_0^x(\cos 2t+2\sin 2t)\,dt=\frac{1}{2}\sin 2x-\cos 2x+1"
        model = type("Model", (), dict(height=(0.557,), equation=(2.91,)))()
        flow = calc.Calculations([[0.0] * 6], model, 42)
        tex = "x" + "=x^2+2x+1" * 9
        boxes = formulas.prepare([(1, tex), (2, chain)])
        rows = [f"${t}$" for t in (tex, chain)]
        result = [(i, p, flow.carry) for i, p, _ in flow.rows(rows, boxes)]
        self.assertGreater(flow.wraps, 0)
        self.assertEqual(result[-1], (1, rows[1], ""))
        self.assertEqual(result[0][2], "=")
        self.assertEqual("".join(p[1:-1] for i, p, _ in result if i == 0), tex)
        self.assertTrue(result[1][1].startswith("$="))

    def test_wrap_keeps_source_and_punctuation(self):
        tex = r"y''-2y'+y=e^x(u+2u'+u'')-2e^x(u+u')+e^xu=e^xu''=(1+2x)e^x\Rightarrow u''=1+2x"
        boxes = formulas.prepare([(2, tex), (3, "x=1")])
        original = copy.deepcopy(boxes)
        raw = "  $" + tex + "$."
        model = type("Model", (), dict(height=(0.52,), equation=(3.0,)))()
        flow = calc.Calculations([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]], model, 123)
        rows = list(flow.rows(["Тогда", raw, "$x=1$", "---", "$x=1$"], boxes))
        self.assertGreater(flow.wraps, 0)
        wrapped = [s for i, s, _ in rows if i == 1]
        self.assertEqual("".join(wrapped).replace("$$", ""), raw)
        self.assertEqual(rows[-3][-1], 1.0)
        self.assertEqual(rows[-1][-1], 0.0)
        for part in wrapped:
            self.assertIn(formulas.canonical(part.strip().rstrip(".")), boxes)
        self.assertEqual({k: boxes[k] for k in original}, original)
        self.assertEqual(
            calc.split_display("Ответ. " + raw, boxes, 3, 2), ["Ответ. " + raw]
        )

    def test_damage_is_rejected(self):
        for packs in [
            None,
            [None],
            [torch.zeros(2, 11, 2)],
            [torch.ones(11, 2)],
            [torch.full((1, 11, 2), float("nan"))],
            [torch.ones(4, 11, 2)],
        ]:
            with self.assertRaises(ValueError):
                styles.derivative_samples(packs)

    def test_prime_count_bounds_and_seed(self):
        from scrawler.formula import LAYOUT_SCALE

        x = torch.linspace(0, 0.1, 11)
        line = torch.stack([x, 6 * x], dim=1)
        samples = styles.derivative_samples([line.repeat(n, 1, 1) for n in (1, 2, 3)])
        cases = ["y'", "y_1''(0)", "z'''", r"\frac{y'}{x'}", "y''''"]
        source = formulas.prepare(list(enumerate(cases, 1)))
        original = copy.deepcopy(source)

        def run():
            w = object.__new__(GeorgFormula)
            w.derivatives = samples
            rng = np.random.default_rng(42)
            result = []
            for tex in cases:
                boxes = source[tex]
                keep, marks = w._prime_marks(boxes, rng)
                if tex == "y''''":
                    self.assertEqual((keep, marks), (boxes, []))
                    continue
                self.assertEqual(len(marks), tex.count("'"))
                self.assertEqual(keep, [g for g in boxes if g["c"] != "2032"])
                for line, g in zip(
                    marks, [g for g in boxes if g["c"] == "2032"], strict=True
                ):
                    x, y, r, b = np.array(g["bbox"]) * LAYOUT_SCALE
                    self.assertTrue(
                        all(x <= u <= r and y <= v <= b for u, v, _ in line)
                    )
                result.extend(marks)
            return result

        self.assertEqual(run(), run())
        self.assertEqual(source, original)

    def test_prime_followed_by_subscript_and_bracket(self):
        tex = "y_1''(0)"
        boxes = formulas.prepare([(1, tex)])[tex]
        before = copy.deepcopy(boxes)
        GeorgFormula._prime_clearance(boxes)
        self.assertEqual(before[:4], boxes[:4])
        shifts = [
            g["bbox"][0] - old["bbox"][0] for g, old in zip(boxes[4:], before[4:])
        ]
        self.assertGreater(min(shifts), 0)
        self.assertAlmostEqual(max(shifts), min(shifts))
        # A fraction rule crosses the cut. Never move a column through it.
        original = before + [dict(c="BAR", bbox=[0, 400, 3000, 450])]
        protected = copy.deepcopy(original)
        GeorgFormula._prime_clearance(protected)
        self.assertEqual(protected, original)

    def test_parenthesis_clearance(self):
        w = object.__new__(GeorgFormula)
        w.derivatives = {1: []}
        w.math_spacing = [[0.01] * 5] * 3
        glyphs = [
            dict(c="29", bbox=[0, -730, 233, 200]),
            dict(c="3D", bbox=[470, -370, 1140, -130]),
            dict(c="31", bbox=[1450, -670, 1750, 0]),
        ]
        w._operator_spaces(glyphs, np.random.default_rng(22))
        self.assertGreater(glyphs[1]["bbox"][0] - glyphs[0]["bbox"][2], 250)
