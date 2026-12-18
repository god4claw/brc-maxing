import unittest

import numpy as np
import torch

from app import styles
from app.style_math import GeorgFormula


class MathMotionTests(unittest.TestCase):
    def test_chain_keeps_its_own_line(self):
        from app.grid import continues

        chain = r"$n_3\mid 5$, $n_3\equiv 1\pmod 3\Rightarrow n_3=1$."
        prose = "Следовательно, обе подгруппы нормальны."
        self.assertFalse(continues(prose, chain))
        self.assertFalse(continues(chain, prose))
        self.assertTrue(continues(prose, prose))

    def test_bad_glyph_samples_fail_closed(self):
        for bad in [
            None,
            [None],
            [torch.zeros((2, 4))],
            [torch.tensor([[43.0, 1.0, 0.0, 0.1], [43.0, 0.0, 0.0, 1.0]])],
            [torch.ones(2, 4)] * 17,
        ]:
            with self.assertRaises(ValueError):
                styles.math_samples(bad)
        for t in (
            torch.ones(3, 5) * float("nan"),
            torch.ones(3, 4),
            torch.tensor([[1.0, 0.0, 1.0, 2.0, 3.0]] * 3),
        ):
            with self.assertRaises(ValueError):
                styles.math_table(t, (3, 5), 3, True)

    def test_picker_does_not_collapse_alternates(self):
        def draw():
            writer = object.__new__(GeorgFormula)
            writer.math_variants = {"x": [[[(0, 0), (1, 1)]], [[(1, 0), (0, 1)]]]}
            rng = np.random.default_rng(42)
            variants = writer._variants(["x", "x", "x"] * 4, rng, 4)
            self.assertEqual(variants[:3] * 4, variants)
            self.assertNotEqual(variants[0], variants[1])
            self.assertNotEqual(variants[2], writer._variants(["x"], rng)[0])
            return variants

        self.assertEqual(draw(), draw())

    def test_clearance_under_long_rules_and_root(self):
        writer = object.__new__(GeorgFormula)
        writer.math_rules = [np.linspace(-0.06, 0.06, 17)]
        root = dict(c="BAR", bbox=[12, 0, 3200, 12], node="msqrt")
        rule = dict(c="BAR", bbox=[12, -10, 20000, 10], node="mfrac")
        keep, marks = writer._pen_marks([root, rule], np.random.default_rng(73))
        self.assertEqual(keep, [root])
        self.assertEqual(len(marks), 1)
        self.assertLessEqual(abs(np.array(marks[0])[:, 1]).max(), 3.38)

    def test_wide_bearings_can_shrink_without_overlapping(self):
        writer = object.__new__(GeorgFormula)
        writer.math_spacing = [[0.1] * 5] * 3
        glyphs = [
            dict(c="31", bbox=[0, 0, 330, 640]),
            dict(c="3D", bbox=[700, 0, 1370, 560]),
            dict(c="32", bbox=[1610, 0, 1950, 650]),
        ]
        writer._operator_spaces(glyphs, np.random.default_rng(42))
        self.assertLess(glyphs[2]["bbox"][0], 1610)
        for a, b in zip(glyphs, glyphs[1:]):
            self.assertGreater(b["bbox"][0] - a["bbox"][2], 50)

    def test_spacing_never_splits_fraction(self):
        writer = object.__new__(GeorgFormula)
        writer.math_spacing = [[1] * 5] * 3
        glyphs = [
            dict(c="31", bbox=[0, 0, 330, 640]),
            dict(c="2B", bbox=[400, 0, 1070, 560]),
            dict(c="32", bbox=[1110, 0, 1450, 650]),
        ]
        rule = dict(c="BAR", bbox=[0, 710, 1500, 740])
        rng = np.random.default_rng(32)
        writer._operator_spaces(glyphs + [rule], rng)
        self.assertEqual(glyphs[2]["bbox"][0], 1110)
        writer._operator_spaces(glyphs, rng)
        self.assertGreater(glyphs[2]["bbox"][0], 1110)
        self.assertEqual(glyphs[2]["bbox"][2] - glyphs[2]["bbox"][0], 340)
