from copy import deepcopy
from unittest import TestCase

import numpy as np

from app import formulas, styles
from app.context_pen import ContextLine, ContextMath, ContextSequence, _bank
from app.grid import Word
from app.style_math import GeorgFormula


class ContextPenTests(TestCase):
    def test_control_and_replay(self):
        self.assertEqual(styles.MODELS["georg-studio4"], styles.MODELS["georg-studio5"])
        a, b = [ContextSequence(29, True) for _ in range(2)]
        choices = set()
        for word in ("Пусть", "Проба") * 20:
            first = a.word(word)
            pe = first.pe(0)
            choices.add(tuple(map(len, pe)))
            self.assertEqual(pe, first.pe(0))
            self.assertEqual(pe, b.word(word).pe(0))
        self.assertEqual(len(choices), 3)

    def test_context_controls_have_the_correct_shape(self):
        profile = styles.load("georg-studio5")
        for c, weights in _bank()[0].items():
            paths = profile.script[c]
            self.assertEqual(weights.shape, (8, sum(map(len, paths)), 2))
            word = ContextSequence(23, True).word("о" + c + "и")
            self.assertTrue(
                np.isfinite(np.vstack(word.controls(1, paths, None)[0])).all()
            )
        seq = ContextSequence(8, True)
        a = seq.word("оно")
        b = a.segment(1, 2)
        paths = profile.script["н"]
        self.assertFalse(
            np.array_equal(
                np.vstack(a.controls(1, paths, None)[0]),
                np.vstack(b.controls(0, paths, None)[0]),
            )
        )

    def test_repeated_alternatives_and_immutable_parameters(self):
        bank = deepcopy(_bank()[1])
        writer = ContextMath(44, True)
        for key in ("x", "y", "d", "+"):
            last = None
            for _ in range(25):
                p = writer.form(key, bank[key][0])
                self.assertNotEqual(writer.previous[key], last)
                self.assertTrue(np.isfinite(np.vstack(p)).all())
                last = writer.previous[key]
        self.assertEqual(bank, _bank()[1])

    def test_nested_roots_and_fraction_rules(self):
        w = GeorgFormula.__new__(GeorgFormula)
        w.motion = ContextMath(32, False)
        tests = [r"\sqrt{\frac{x}{y}}", r"\sqrt[3]{\sqrt{x}}", r"\sqrt{u}\cdot\sqrt{v}"]
        boxes = formulas.prepare(enumerate(tests, 1))
        for i, k in enumerate(tests):
            old = deepcopy(boxes[k])
            keep, marks = w._gesture_marks(boxes[k])
            self.assertEqual(old, boxes[k])
            self.assertEqual(len(marks), [1, 2, 3][i])
            self.assertEqual(sum(g["c"] == "BAR" for g in keep), int(i == 0))
            self.assertFalse(any(g["c"] == "221A" for g in keep))
            self.assertTrue(np.isfinite(np.vstack(marks)).all())

    def test_differential_preserves_bar_and_index(self):
        w = GeorgFormula.__new__(GeorgFormula)
        w.motion = ContextMath(13, True)
        keys = ["dy", r"\frac{dy}{dx}", r"\sqrt{dx}", r"dy^2"]
        for k, g in formulas.prepare(enumerate(keys, 1)).items():
            before = deepcopy(g)
            w._differential_spaces(g)
            if k == "dy":
                self.assertGreater(g[1]["bbox"][0], before[1]["bbox"][0])
            else:
                self.assertEqual(g, before)

    def test_line_preserves_shared_bearings(self):
        segments = [
            np.array([[2.0, 0.5], [4.0, 0.25]]),
            np.array([[4.0, 0.25], [5.0, 0.8]]),
        ]
        row = [Word(segments, 5, 0, 0, "тест")]
        ContextLine(36, False).apply(row, 1)
        np.testing.assert_array_equal(segments[0][-1], segments[1][0])

    def test_writer_radical_shapes_and_bar_clearance(self):
        for georg in (False, True):
            motion = ContextMath(25, georg)
            turns = []
            for _ in range(60):
                p = np.array(motion.root([0, 0, 88, 125], 410, 45))
                turns.append(p[-1, 1] - p[-4, 1] > 8)
                bar = p[(p[:, 0] > 90) & (p[:, 0] < 410), 1]
                self.assertLess(bar.max(), 0.14 * 45)
                self.assertGreater(bar.min(), -0.78 * 45)
                self.assertLess(p[:, 0].max(), 415)
                self.assertLess(
                    np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).max(), 30
                )
            if georg:
                self.assertFalse(any(turns))
            else:
                self.assertGreater(sum(turns), 40)
                self.assertFalse(all(turns))

    def test_rule_ink_stays_between_rows(self):
        for georg in (False, True):
            motion = ContextMath(89, georg)
            for span in (24, 90, 600):
                bars = np.array([motion.rule(0, span, 11, 45) for _ in range(24)])
                self.assertLess(abs(bars[:, :, 1] - 11).max(), 0.16 * 45)
                self.assertGreater(np.std(bars[:, 12, 1]), 0.1)
                self.assertTrue((np.diff(bars[:, :, 0], axis=1) > 0).all())

    def test_denominator_radical_respects_ceiling(self):
        for georg in (False, True):
            motion = ContextMath(91, georg)
            for _ in range(50):
                path = motion.root([0, 0, 90, 120], 560, 45, rise_limit=4)
                self.assertGreaterEqual(np.min(np.array(path)[:, 1]), -4)
