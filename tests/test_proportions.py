import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app import pen, proportions
from training.fit_proportions import fit


class WidthTests(unittest.TestCase):
    def test_limit_and_exclusions(self):
        points = np.array([[0., 0.], [1., 1.], [2., .2]])
        paths = [points[:2], points[1:]]
        for x, scale in [(20, 1.12), (-20, .88)]:
            weights = np.array([x, 0, 0, 0, 0, 0])
            result = proportions.adjust("тогда", paths, weights)
            np.testing.assert_allclose(result[0][-1], result[1][0])
            np.testing.assert_allclose(result[1], points[1:] * [scale, 1.])
            for text in ["если то", "не", "№1", "x", "слово,"]:
                self.assertIs(proportions.adjust(text, paths, weights), paths)
        self.assertIs(proportions.adjust("тогда", paths, None), paths)

    def test_robust_fit(self):
        p = np.array([[0., 0.], [2., 1.]])
        data = [("слово", p * [1.1, 1.], p)] * 15
        with self.assertRaises(ValueError):
            fit(data[:3])
        weights = fit(data + [("слово", p * [.001, 1.], p)])
        result = proportions.adjust("слово", [p], weights)
        self.assertTrue(2.1 < result[0][-1, 0] < 2.24)

    def test_retry_is_local_and_checked(self):
        writer = pen.Writer.__new__(pen.Writer)
        writer.refs = SimpleNamespace(variation={}, flow=False, width_fit=np.ones(6))
        writer.script = {"а": True}
        writer.seed, writer.calls, writer.attempts = 12, 0, 2
        writer.metrics = []
        writer.spacing = 1.5
        bad = [np.array([[0., 0.], [1., 1.]])]
        good = [np.array([[0., 0.], [3., 1.]])]
        with patch("app.script.render", side_effect=[(1, bad, 0), (0, good, 1)]) as draw, \
             patch("app.script.evaluate", return_value=2):
            paths, suspect = writer.prose("тогда")
        self.assertEqual(draw.call_count, 2)
        self.assertIs(paths, good)
        self.assertFalse(suspect)
        self.assertEqual(writer.calls, 1)
        self.assertTrue(writer.metrics[0]["repaired"])
