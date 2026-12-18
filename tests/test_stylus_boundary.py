import unittest
from unittest.mock import patch, Mock

import numpy as np

from training.stylus_boundary import trace, fit, Boundary, mismatch, select, POLICIES
from training.stylus_boundary_study import pick
from training.stylus_boundary_report import pool_rows


def word():
    # Long body and a detached point. A long pen-up displacement is not ink.
    return np.array([[0, 0, 0], [1, 1, 0], [1, 0, 1], [9, 0, 1]], dtype=float)


class BoundaryTests(unittest.TestCase):
    def test_detached_point(self):
        y = trace(word())
        self.assertAlmostEqual(np.sum(y[:56] ** 2), 1)
        np.testing.assert_array_equal(y[56:59], [1, 0, 1])
        self.assertEqual(mismatch(y, y, 1), (0.0, 0.0))
        x = word()
        x[-1, 2] = 0
        np.testing.assert_array_equal(trace(x), y)

    def test_unchanged_under_scale_and_translation(self):
        q = word()
        q[:, :2] *= 3
        q[0, :2] += [7, -5]
        np.testing.assert_allclose(trace(q), trace(word()), atol=1.0e-7)

    def test_fitting_and_shape(self):
        refs = [("three", word()), ("pen", word())]
        prior = fit([refs])
        y = Boundary.from_refs(refs, prior).predict("ink")
        self.assertEqual(y.shape, (123,))
        self.assertTrue(np.isfinite(y).all())

    def test_no_candidates_survive(self):
        x = word()
        batch = {"lines": [x, x], "cer": [1, 0], "retime": [0, 1]}
        stats = Mock()
        stats.predict.return_value = (1, 1)
        prof = Mock()
        prof.predict.return_value = trace(x)
        with patch("training.stylus_boundary.penalty", return_value=[0, 0, 0]):
            options, picks = select(
                "pen", x, 0, 0, [batch] * 3, stats, prof, prof, prof
            )
        self.assertEqual(len(options), 1)
        self.assertEqual(set(picks.values()), {0})

    def test_selection_rejects_bad_reading_or_shape(self):
        rows = {k: {"relative": [0.0] * 14} for k in POLICIES}
        rows["breaks"]["relative"][0] = -0.4
        stats = {"arms": rows}
        self.assertEqual(pick(stats), "breaks")
        for idx in (5, 6, 13):
            rows["breaks"]["relative"][idx] = 0.02
            self.assertEqual(pick(stats), "g20")
            rows["breaks"]["relative"][idx] = 0

    def test_disjoint_groups_and_words(self):
        r = {"group": 32, "word": "pen"}
        self.assertEqual(pool_rows([[r]]), [r])
        with self.assertRaises(ValueError):
            pool_rows([[r], [r]])
        with self.assertRaises(ValueError):
            pool_rows([[dict(r, group=31)]])
