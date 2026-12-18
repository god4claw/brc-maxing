import copy
import unittest

import numpy as np
import torch

from app import formulas, styles
from app.style_math import GeorgFormula
from scrawler.formula import LAYOUT_SCALE


class MathFunctionTests(unittest.TestCase):
    def setUp(self):
        self.writer = object.__new__(GeorgFormula)
        self.samples = [
            torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.4]]),
            torch.tensor([[1.0, 0.0, 0.4], [0.0, 1.0, 0.0]]),
        ]
        self.writer.math_functions = styles.function_samples(
            dict.fromkeys(["sin", "cos", "ln"], self.samples)
        )
        self.rng = np.random.default_rng(42)

    def test_bad_functions(self):
        self.assertEqual(styles.function_samples({}), {})
        for groups in (
            None,
            {"x": self.samples},
            {"ln": []},
            {"ln": self.samples * 9},
            {"ln": [torch.ones(2, 4)] * 2},
            {"cos": [torch.zeros(2, 3)] * 2},
            {"sin": [self.samples[0] * float("nan")] * 2},
        ):
            with self.assertRaises(ValueError):
                styles.function_samples(groups)

    def test_whole_names_only(self):
        formulas_to_keep = [
            r"\sinh x",
            r"\cosh x",
            r"\arcsin x",
            "sin",
            "ln",
            r"\mathrm{s}\quad\mathrm{in}",
            r"\mathrm{s}_{\mathrm{in}}",
            r"\frac{\mathrm{l}}{\mathrm{n}}",
        ]
        for boxes in formulas.prepare(list(enumerate(formulas_to_keep, 1))).values():
            keep, drawn = self.writer._function_marks(boxes, self.rng)
            self.assertEqual(keep, boxes)
            self.assertEqual(drawn, [])

    def test_fraction_power_and_distinct_forms(self):
        tex = r"\frac{\sin^2 x}{\cos x}+\ln x+\ln x"
        boxes = formulas.prepare([(1, tex)])[formulas.canonical(tex)]
        before = copy.deepcopy(boxes)
        keep, drawn = self.writer._function_marks(boxes, self.rng)
        self.assertEqual(boxes, before)
        self.assertEqual(len(drawn), 4)
        self.assertEqual(
            [g["c"] for g in keep],
            ["32", "1D465", "1D465", "BAR", "2B", "1D465", "2B", "1D465"],
        )
        self.assertLess(
            max(y for x, y, p in drawn[0]), keep[3]["bbox"][1] * LAYOUT_SCALE
        )
        self.assertGreater(
            min(y for x, y, p in drawn[1]), keep[3]["bbox"][3] * LAYOUT_SCALE
        )
        self.assertLess(
            np.diff(np.array(drawn[2])[:, 1])[0] * np.diff(np.array(drawn[3])[:, 1])[0],
            0,
        )
        fresh = object.__new__(GeorgFormula)
        fresh.math_functions = self.writer.math_functions
        self.assertEqual(
            fresh._function_marks(boxes, np.random.default_rng(42)), (keep, drawn)
        )
