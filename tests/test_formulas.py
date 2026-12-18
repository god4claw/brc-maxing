from subprocess import CompletedProcess
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from app import formulas, pen, styles
from app.style_math import GeorgFormula


class FormulaTests(TestCase):
    def test_multiple_integrals_keep_limits_and_region(self):
        for tex, count in [(r"\iint_D", 2), (r"\iiint_0^1", 3)]:
            first, *scripts = formulas._batch([tex])[0]["glyphs"]
            prepared = formulas.prepare([(1, tex)])[tex]
            self.assertEqual(prepared[count:], scripts)
            self.assertEqual([g["c"] for g in prepared[:count]], ["222B"] * count)
            self.assertEqual(prepared[0]["bbox"][:2], first["bbox"][:2])
            self.assertEqual(prepared[count - 1]["bbox"][2:], first["bbox"][2:])

    def test_fraction_after_digit_and_cyrillic(self):
        # The old integer detector parsed the synthetic BAR / TEXT names as hex.
        with patch(
            "scrawler.formula.FormulaWriter._compose_layout", return_value=([], [])
        ):
            writer = object.__new__(GeorgFormula)
            for boxes in formulas.prepare(
                [(1, r"\frac{1}{2}"), (2, r"2\text{ при }x")]
            ).values():
                writer._compose_layout(boxes, np.random.default_rng(1))
                self.assertFalse(writer._integer)

    def test_real_layout_batch(self):
        text = r"""$$
\frac{1}{2}
$$
\[\int\frac{dx}{x^2+4}\]
Ответ \(\tg y\)
$\frac{1}{2}$"""
        with patch.object(formulas, "_batch", wraps=formulas._batch) as batch:
            prepared = pen.preflight(text)
            self.assertEqual(len(prepared), 3)
            batch.assert_called_once()
            self.assertIn("BAR", [g["c"] for g in prepared[r"\frac{1}{2}"]])
            self.assertIn(r"\operatorname{t\,g} y", prepared)

    def test_invalid_fails_before_preview(self):
        with patch.object(pen, "Writer") as writer, patch("app.pen.select"):
            with self.assertRaisesRegex(ValueError, "Строка 3 .*close brace"):
                pen.generate("Текст\n---\n" + r"$\frac{1}{2$", [], lambda _: None, 77)
            writer.assert_not_called()
        for row in [r"$\mystery{x}$", r"$\left(x$", r"\[x", r"$$", r"$x"]:
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "Строка 1"):
                pen.preflight(row)

    def test_runtime_errors_are_actionable(self):
        for result in (
            CompletedProcess([], 1, "", "ERR_MODULE_NOT_FOUND"),
            CompletedProcess([], 0, "", ""),
            CompletedProcess([], 0, "bad json", ""),
        ):
            with (
                patch("subprocess.run", return_value=result),
                self.assertRaisesRegex(ValueError, "repair-math"),
            ):
                formulas.probe()

    def test_curves_and_coherent_variants(self):
        style = styles.load("georg")
        self.assertEqual(len(style.curves), 46)
        self.assertTrue(set("0123456789G∫xdξ") <= style.curves.keys())
        writer = object.__new__(GeorgFormula)
        writer.curves = style.curves
        samples = writer._variants(
            ["A", "B", "y", "1", "2", "x"] * 2, np.random.default_rng(23), 2
        )
        self.assertEqual(len(samples), 12)
        self.assertNotEqual(samples[0], samples[6])
        for q in samples:
            self.assertTrue(np.isfinite(np.concatenate(q["strokes"])).all())

    def test_compact_limits_preserve_script_anchors(self):
        writer = object.__new__(GeorgFormula)
        writer.curves = {"∫": []}
        for compact in (False, True):
            writer.compact_limits = compact
            integral = dict(c="222B", bbox=[55, -1361, 944, 861])
            upper = dict(c="34", bbox=[1066, -1567, 1379, -1088])
            y = dict(c="1D466", bbox=[2158, -442, 2633, 205])
            writer._calibrate([integral, upper, y])
            self.assertEqual(upper["bbox"], [1066, -1567, 1379, -1088])
            self.assertEqual(integral["bbox"][2] < 944, compact)
            self.assertEqual(y["bbox"][3] < 250, compact)

    def test_xi_loop_has_room_only_on_the_baseline(self):
        writer = object.__new__(GeorgFormula)
        writer.curves = styles.load("georg").curves
        for height, extra, expand in [
            (909, [], True),
            (580, [], False),
            (909, [dict(c="BAR", bbox=[0, 50, 700, 70])], False),
            (909, [dict(c="31", bbox=[200, 1000, 350, 1200])], False),
        ]:
            xi = dict(c="1D709", bbox=[0, 0, 400, height])
            writer._calibrate([xi, *extra])
            self.assertEqual(xi["bbox"][3] > height, expand)

    def test_layout_cache_is_not_mutated(self):
        writer = object.__new__(GeorgFormula)
        writer.boxes = formulas.prepare([(1, r"\int_0^1 x\,dx")])
        original = repr(writer.boxes)
        with (
            patch.object(writer, "_own_marks", return_value=([], [])),
            patch.object(writer, "_compose_layout", return_value=([], [])),
        ):
            writer.compose(next(iter(writer.boxes)), np.random.default_rng(0))
        self.assertEqual(repr(writer.boxes), original)

    def test_loop_is_local_to_formulas_with_variable_l(self):
        writer = object.__new__(GeorgFormula)
        rng = np.random.default_rng(42)
        with patch(
            "scrawler.formula.FormulaWriter._compose_layout",
            side_effect=lambda *args: writer._loop_l,
        ):
            self.assertTrue(writer._compose_layout([{"c": "1D459"}], rng))
            self.assertFalse(writer._loop_l)
            self.assertFalse(writer._compose_layout([{"c": "6C"}, {"c": "6E"}], rng))
            self.assertTrue(writer._compose_layout([{"c": "2113"}], rng))

    def test_modular_equivalence_has_three_distinct_bars(self):
        writer = object.__new__(GeorgFormula)
        writer.curves = styles.load("georg").curves
        for sample in writer._variants(["≡"] * 20, np.random.default_rng(42)):
            bars = [np.asarray(s) for s in sample["strokes"]]
            self.assertEqual(len(bars), 3)
            for a, b in zip(bars, bars[1:]):
                self.assertLess(a[:, 1].max(), b[:, 1].min())
