from copy import deepcopy
from unittest import TestCase

import numpy as np

from app import formulas, styles
from app.hand_dynamics import MathMotion, PenSequence
from app.style_math import GeorgFormula


class DynamicsTests(TestCase):
    def test_repeated_initials_and_retries(self):
        for georg in (True, False):
            a, b = [PenSequence(31, georg) for _ in range(2)]
            first = a.word("Пусть")
            other = b.word("Пусть")
            self.assertEqual(first.pe(0), other.pe(0))
            changed = []
            for _ in range(6):
                changed.append(first.letter(first.pe(0), 0, "П")[0])
            np.testing.assert_array_equal(changed[0], changed[-1])
            second = a.word("Проба")
            np.testing.assert_array_equal(second.values, b.word("Проба").values)
            self.assertFalse(np.allclose(first.pe(0), second.pe(0)))
            np.testing.assert_array_equal(
                second.segment(1, 3).values, second.values[1:3]
            )

    def test_shared_anchors_and_finite_ligatures(self):
        for georg in (True, False):
            for token in ("Про", "Т", "п"):
                pts = [np.array([[0.0, 0.0], [1, 1]]), np.array([[1.0, 1.0], [1, 0]])]
                seq = PenSequence(357, georg)
                for _ in range(12):
                    paths = seq.word(token).letter(pts, 0, token)
                    np.testing.assert_array_equal(paths[0][-1], paths[1][0])
                    self.assertTrue(np.isfinite(paths).all())
                np.testing.assert_array_equal(pts[0][-1], [1, 1])

    def test_zero_choice_is_local_and_distinct(self):
        motion = MathMotion(51, True)
        source = [[(0.0, 0.0), (0.85, 0.2), (0.35, 1.0), (0.0, 0.0)]]
        history = []
        for _ in range(24):
            p = motion.form("0", source)[0]
            self.assertTrue(np.isfinite(p).all())
            self.assertGreater(np.ptp(p[:, 0]), 0.48)
            history.append(motion.last["zero"])
        self.assertEqual(len(set(history)), 4)
        self.assertTrue(all(i != j for i, j in zip(history, history[1:])))

    def test_fraction_variation_is_bounded_even_on_long_bars(self):
        motion = MathMotion(25, True)
        for width in (0.25, 1, 25):
            for _ in range(10):
                rule = np.asarray(motion.rule(0, width, 0, 1))
                self.assertTrue((np.diff(rule[:, 0]) > 0).all())
                self.assertLessEqual(np.abs(rule[:, 1]).max(), min(width, 2.7) * 0.0431)
                np.testing.assert_array_equal(rule[:, 2], 0.5)

    def test_operator_spacing_protects_stacked_expressions(self):
        writer = GeorgFormula.__new__(GeorgFormula)
        writer.motion = MathMotion(74, True)
        examples = [r"\frac{12/3}{(x)(y)}", "12/3", "(x)(y)", r"x^{2/3}"]
        boxes = formulas.prepare(enumerate(examples, 1))
        for i, k in enumerate(examples):
            glyphs = deepcopy(boxes[k])
            writer._operator_spaces(glyphs, writer.motion.spacing_rng)
            if i in (0, 3):
                self.assertEqual(glyphs, boxes[k])
            else:
                self.assertGreater(glyphs[-1]["bbox"][0], boxes[k][-1]["bbox"][0])

    def test_division_marks_and_old_profile(self):
        for v in ("georg-studio3", "georg-studio4"):
            self.assertEqual(styles.MODELS[v], styles.MODELS["georg-studio2"])
        writer = GeorgFormula.__new__(GeorgFormula)
        writer.motion = MathMotion(23, True)
        writer._glyphs = {}  # No neural fallback should be needed here.
        for code, count in (("2F", 1), ("F7", 3), ("3A", 2)):
            glyph = {"c": code, "bbox": [10.0, 0.0, 450.0, 800.0]}
            remaining, marks = writer._own_marks([glyph], np.random.default_rng(39))
            self.assertEqual(remaining, [])
            self.assertEqual(len(marks), count)
            self.assertTrue(np.isfinite(np.vstack(marks)).all())
