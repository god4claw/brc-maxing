from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from app import legibility, pen


class InkQuality(TestCase):
    def test_limit_only_excess_points(self):
        model = Mock()
        model._durations.return_value = [50] * 7
        ref = dict(spread=1.0, semb=None)
        legibility.limit_spread(model, ref, "положим")
        self.assertAlmostEqual(ref["spread"], 0.66)
        model._durations.return_value = [28] * 7
        legibility.limit_spread(model, ref, "положим")
        self.assertAlmostEqual(ref["spread"], 0.66)

    def test_dot_budget(self):
        main = np.linspace([0.0, -1.0], [1.0, 0.0], 16)
        pts = np.vstack([main, [0.45, -1.3], [0.85, -1.3]])
        lifts = np.r_[np.zeros(15), 1, 1, 1]
        self.assertEqual(legibility.defects(pts, lifts, "ё"), 0)
        self.assertEqual(legibility.defects(pts, lifts, "й"), 1)
        self.assertEqual(legibility.defects(pts, lifts, "е"), 2)
        self.assertEqual(legibility.defects(pts, lifts, "е:"), 0)

    def test_ink_heap_scores_worse_than_regular_strokes(self):
        p = np.linspace([0.0, -1.0], [0.2, 0.0], 13)
        pen_up = np.tile(np.r_[np.zeros(12), 1], 8)
        tangled = np.tile(p, (8, 1))
        neat = np.vstack([p + [i, 0] for i in range(8)])
        self.assertEqual(legibility.defects(neat, pen_up, "тест"), 0)
        self.assertGreater(legibility.defects(tangled, pen_up, "тест"), 1)

    def test_retime_respects_lifts_and_endpoints(self):
        part = [[0.0, 0.0, 0], [0.1, 0.0, 0], [0.2, 0.0, 0], [0.6, 0.0, 1]]
        q = np.array(part + part)
        q[4, 0] = 4.0
        new = legibility.retime(q)
        np.testing.assert_allclose(new[:, 0], [0, 0.3, 0.3, 0.3, 4, 0.3, 0.3, 0.3])
        np.testing.assert_array_equal(new[:, 2], q[:, 2])
        self.assertEqual(q[1, 0], 0.1)

    def test_retry_despite_recognizer_match(self):
        w = object.__new__(pen.Writer)
        w.calls = 0
        w.metrics = []
        w._trial = Mock(return_value=(None, {}, dict(error=0)))
        w._proof = Mock(
            return_value=(
                np.array([[0.0, 0.0], [1.0, 1.0]]),
                np.array([0, 1]),
                0.0,
                0.0,
            )
        )
        with patch.object(legibility, "defects", side_effect=[1.5, 0.0]):
            _, warn = w.prose("положим")
        self.assertFalse(warn)
        self.assertEqual(w._trial.call_count, 2)
        self.assertEqual(w.metrics[0]["retries"], 1)

    def test_flag_persistent_flecks_even_when_recognized(self):
        w = object.__new__(pen.Writer)
        w.calls = 0
        w.metrics = []
        w._trial = Mock(return_value=(None, {}, dict(error=0)))
        main = np.linspace([0.0, -1.0], [1.0, 0.0], 16)
        pts = np.vstack([[0.0, -1.4], main])
        lifts = np.r_[1, np.zeros(15), 1]
        w._proof = Mock(return_value=(pts, lifts, 0.0, 0.0))
        _, warn = w.prose("положим")
        self.assertTrue(warn)
        self.assertEqual(w._trial.call_count, 3)
        self.assertFalse(w.metrics[0]["repaired"])

    def test_number_sign_does_not_depend_on_ocr(self):
        w = object.__new__(pen.Writer)
        w.prose = Mock(return_value=([np.array([[0.0, 0.0], [1.0, 1.0]])], False))
        w.writer = Mock()
        w.writer.compose.return_value = ([[[0.0, 0.0], [0.2, 1.0]]], [])
        w.rng = np.random.default_rng(42)
        paths, warn = w.part(False, "Задача №12.")
        w.prose.assert_called_once_with("Задача")
        w.writer.compose.assert_called_once_with("12", w.rng)
        self.assertFalse(warn)
        self.assertEqual(len(paths), 6)
        groups = [paths[0], np.concatenate(paths[1:4]), *paths[4:]]
        for left, right in zip(groups, groups[1:]):
            self.assertLess(left[:, 0].max(), right[:, 0].min())
