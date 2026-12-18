import unittest

import numpy as np
from training.stylus_continuity import (
    assess,
    field,
    gap_features,
    layout,
    link,
    fit_gap,
)
from training.stylus_continuity_study import choose
from training.stylus_rank import lifts


def pen_line():
    q = np.tile([0.05, 0.03, 0.0], (23, 1))
    q[[6, 14, -1], 2] = 1.0
    q[[7, 15], :2] = [0.12, 0.025]
    return q


def confident(q):
    coef = np.zeros_like(gap_features(q[:, :2].cumsum(0), 6, 7))
    coef[0] = 10
    return coef


class ContinuityTests(unittest.TestCase):
    def test_letter_location(self):
        # Same endpoints, same letter classes and histograms.
        a, b = layout("acoe"), layout("aoce")
        np.testing.assert_array_equal(a[:-104], b[:-104])
        self.assertFalse(np.array_equal(a, b))
        with self.assertRaises(ValueError):
            layout("a1b")

    def test_grid_mass_at_edges(self):
        q = pen_line()
        q[:-1, 2] = 0  # Direction pairs at lag six require 13 continuous points.
        xy = q[:, :2].cumsum(0)
        both = field(q)
        self.assertEqual(len(both), 388)
        self.assertAlmostEqual(np.sum(both[288:323] ** 2), 1.0)
        rev = q.copy()
        rev[:, :2] = np.diff(xy[::-1], axis=0, prepend=[[0.0, 0.0]])
        np.testing.assert_allclose(field(rev)[288:323], both[288:323], atol=1e-7)

    def test_preserve_original_points_and_terminal(self):
        q = pen_line()
        initial = q.copy()
        for count in (0, 1, 2):
            new = link(q, confident(q), count)
            self.assertEqual(lifts(new), 2 - count)
            self.assertEqual(new[-1, 2], 1.0)
            xy = new[:, :2].cumsum(0)
            for point in q[:, :2].cumsum(0):
                self.assertLess(np.linalg.norm(xy - point, axis=1).min(), 1e-8)
            np.testing.assert_allclose(q[:, :2].sum(0), xy[-1])
        np.testing.assert_array_equal(q, initial)

    def test_keep_marks_and_reverse_jumps(self):
        for size in [-0.1, 1.0]:
            q = pen_line()
            q[[7, 15], 0] = size
            np.testing.assert_array_equal(link(q, confident(q), 2), q)
        q = pen_line()
        q[[7, 15], 2] = 1
        np.testing.assert_array_equal(link(q, confident(q), 2), q)
        q = pen_line()
        np.testing.assert_array_equal(link(q, -confident(q), 2), q)

    def test_length_specific_recognition(self):
        class Reader:
            stoi = {"a": 1}

            def _read(self, batch):
                # If mixed lengths reach the recognizer, this fails.
                npoints = np.stack(batch).shape[1]
                return [[1, 1, 1], ([1] if npoints > 23 else [1, 1, 1])]

        q = pen_line()
        trial = link(q, confident(q), 2)
        out = assess(Reader(), "aaa", {"control": q, "one": trial, "two": trial.copy()})
        self.assertTrue(out["control"][-1])
        for k in ("one", "two"):
            self.assertFalse(out[k][-1])
            np.testing.assert_array_equal(out[k][0], q)

    def test_gap_fit(self):
        coef = fit_gap([([1, -0.8], 0), ([1, 0.9], 1)] * 10)
        self.assertGreater(coef[1], 0)

    def test_reject_cer_and_shape_regressions(self):
        info = {
            "arms": {
                "g20": {"utility": 0.0, "relative": [0.0] * 14},
                "test": {"utility": -0.02, "relative": [0.0] * 14},
            }
        }
        self.assertEqual(choose(info), "test")
        for idx in (5, 6, 13):
            v = info["arms"]["test"]["relative"]
            v[idx] = 0.05
            self.assertEqual(choose(info), "g20")
            v[idx] = 0.0
