from copy import deepcopy
from unittest import TestCase

import numpy as np

from app import formulas, styles
from app.grid import Word
from app.placement import LineMotion, ScriptPlacement


class PlacementTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = [
            r"\int_{10}^{n+1} x_i^2",
            r"\sum_{k=1}^{n} x_k^{a_i}",
            r"\frac{1+x_1^2}{y_2^3}+\sqrt{x^2+1}",
            r"\iint_0^1",
            r"\hat x + f'(t)",
            r"\int_0^1 x\,dx",
            r"\int\limits_0^1 x\,dx",
        ]
        cls.boxes = formulas.prepare(enumerate(cls.examples, 1))

    def render(self, i, seed=4, georg=True):
        glyphs = deepcopy(self.boxes[self.examples[i]])
        ScriptPlacement(seed, georg).apply(glyphs)
        return glyphs

    def test_group_order_nested_and_multiple_integrals(self):
        for i, roles in [(0, ["base", "up", "down"]), (1, ["base", "down", "up"])]:
            gs = self.boxes[self.examples[i]]
            self.assertEqual(
                list(dict.fromkeys(g["groups"][-1][2] for g in gs[:5])), roles
            )
        self.assertEqual(
            [item[2] for item in self.render(1)[-2]["groups"]], ["down", "up"]
        )
        self.assertEqual(
            [g["groups"][0][2] for g in self.render(3)], ["base", "base", "up", "down"]
        )

    def test_no_internal_drift_in_compound_limits(self):
        original = self.boxes[self.examples[0]]
        for seed in range(24):
            result = self.render(0, seed)
            for block in (slice(1, 4), slice(4, 6)):
                delta = np.subtract(
                    [g["bbox"] for g in result[block]],
                    [g["bbox"] for g in original[block]],
                )
                np.testing.assert_allclose(
                    delta, np.tile(delta[0], (len(delta), 1)), atol=1e-8
                )
            self.assertLess(result[1]["bbox"][3], result[4]["bbox"][1])

    def test_seed_style_and_integral_attachment(self):
        self.assertEqual(self.render(5), self.render(5))
        self.assertNotEqual(self.render(5), self.render(5, georg=False))
        self.assertNotEqual(self.render(5), self.render(5, seed=12))
        for georg in (False, True):
            for seed in range(50):
                base, up, down, *_ = self.render(5, seed, georg)
                self.assertLess(up["bbox"][3], 0)
                self.assertGreater(down["bbox"][1], 0)
                self.assertGreater(up["digit_boost"], 1.0)
                self.assertEqual(base["bbox"], self.boxes[self.examples[5]][0]["bbox"])
                self.assertFalse(
                    any("digit_boost" in g for g in self.boxes[self.examples[5]])
                )

    def test_no_new_box_intersections_and_no_rule_or_accent_motion(self):
        def overlaps(glyphs):
            boxes = [g["bbox"] for g in glyphs]
            return {
                (i, j)
                for i, (l, t, r, b) in enumerate(boxes)
                for j, (x, y, u, v) in enumerate(boxes[:i])
                if min(r, u) - max(l, x) > 1e-6 and min(b, v) - max(t, y) > 1e-6
            }

        self.assertEqual(self.render(4), self.boxes[self.examples[4]])
        for i, tex in enumerate(self.examples):
            old = self.boxes[tex]
            for seed in range(32):
                new = self.render(i, seed, bool(seed % 2))
                self.assertFalse(overlaps(new) - overlaps(old), (tex, seed))
                for a, b in zip(old, new, strict=True):
                    if a["c"] == "BAR":
                        self.assertEqual(a, b)

    def test_line_motion_keeps_width_and_rigid_inline_math(self):
        paths = [np.array([[0.0, 0.0], [2.0, -1.0], [4.0, 0.0]])]
        row = [Word(deepcopy(paths), 4.0, 1.0, 1, "слово", i == 2) for i in range(7)]
        other = deepcopy(row)
        for sample in (row, other):
            LineMotion(501, True).apply(sample, 0.8)
        for a, b in zip(row, other, strict=True):
            np.testing.assert_array_equal(a.paths[0], b.paths[0])
            np.testing.assert_array_equal(a.paths[0][:, 0], paths[0][:, 0])
        self.assertGreater(np.std([w.paths[0][0, 1] for w in row]), 0.01)
        np.testing.assert_allclose(
            np.diff(row[2].paths[0], axis=0), np.diff(paths[0], axis=0)
        )

    def test_independent_selection_with_shared_weights(self):
        self.assertEqual(styles.MODELS["georg-studio3"], styles.MODELS["georg-studio2"])
        self.assertEqual(styles.load("georg-studio3").name, "georg-studio3")
        self.assertEqual(
            "matvey-studio3" in styles.MODELS, "matvey-studio2" in styles.MODELS
        )
