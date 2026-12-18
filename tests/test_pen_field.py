import unittest

import numpy as np
import torch

from app import pen_field as pf, script, styles
from app.symbol_motion import SymbolMotion, notebook_number


class FieldTests(unittest.TestCase):
    def test_strict_bundle(self):
        zeros = [torch.zeros(shape) for shape in ((4, pf.FEATURES), 4, (5, 4), 5)]
        self.assertIsNone(pf.unpack(None))
        for bad in (0.0, -1.0, 1.5, float("nan")):
            with self.assertRaises(ValueError):
                pf.unpack([*zeros, torch.tensor(bad)])
        for alt in (torch.ones(4, 4), zeros[0].double(), zeros[0] * float("inf")):
            with self.assertRaises(ValueError):
                pf.unpack([alt, *zeros[1:], torch.tensor(0.7)])

    def test_same_map_on_either_side_of_join(self):
        p = [
            np.array([[1.0, 0.0], [2.0, -1.0], [3.0, 1.0]]),
            np.array([[3.0, 1.0], [4.0, 0.2]]),
        ]
        field = np.random.default_rng(42).uniform(-1, 1, (pf.KNOTS, 5))
        a, b = pf.move(p, field)
        np.testing.assert_array_equal(a[-1], b[0])
        np.testing.assert_allclose(np.ptp(np.vstack([a, b]), 0), [3, 2])
        for word in ("Р", "x", "=", "42", "я", "а" * 19):
            self.assertIs(pf.refine(p, word, object()), p)

    def test_fresh_profile_all_initial_variants(self):
        st = styles.load("georg-studio2")
        self.assertIsNotNone(st.pen_field)
        self.assertIsNone(styles.load("georg").pen_field)

        def draw(seed):
            _, p, _ = script.render(
                st.script,
                "Результат",
                0.8,
                seed,
                2,
                st.variation,
                flow=True,
                georg=True,
                notebook_caps=True,
            )
            out = pf.refine(p, "Результат", st.pen_field)
            np.testing.assert_allclose(
                np.ptp(np.vstack(p), 0), np.ptp(np.vstack(out), 0)
            )
            return np.vstack(out)

        for i in range(12):
            np.testing.assert_array_equal(draw(i), draw(i))

    def test_marks_keep_stacked_boxes_and_clearance(self):
        for geo in (True, False):
            m = SymbolMotion(42, geo)
            boxes = [
                dict(c="=", bbox=[0, 0, 350, 170]),
                dict(c="BAR", bbox=[-10, 230, 380, 250]),
            ]
            m.position(boxes, str)
            self.assertEqual(boxes[0]["bbox"], [0, 0, 350, 170])
            paths = [[(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 1.0)]]
            samples = []
            for _ in range(50):
                a, b = m.form("=", paths)
                self.assertLess(a[:, 1].max(), b[:, 1].min())
                samples.append(np.vstack([a, b]).round(4).tobytes())
            self.assertEqual(len(set(samples)), len(samples))
            self.assertEqual(paths[0][0], (0.0, 0.0))
            b = [dict(c="=", bbox=[500 * i, 0, 500 * i + 350, 170]) for i in range(10)]
            m.position(b, str)
            self.assertGreater(
                np.std([(g["bbox"][1] + g["bbox"][3]) / 2 for g in b]), 10
            )

    def test_heading_clearance(self):
        last = None
        rng = np.random.default_rng(48)
        digits = [np.array([[0.0, -1.0], [0.6, 0.0]])]
        for _ in range(32):
            (sign, digit), i = notebook_number(digits, rng, last)
            self.assertNotEqual(last, i)
            self.assertLess(sign[:, 0].max(), digit[:, 0].min())
            np.testing.assert_allclose(
                np.diff(digit, axis=0), np.diff(digits[0], axis=0)
            )
            last = i
