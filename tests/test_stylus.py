import unittest
from unittest.mock import patch
import numpy as np
from training.stylus_study import decode, split
from training.stylus_calibration import apply, learn
from training.stylus_guidance import scaffold, guided
from training.stylus_result import shape
import torch


class Stylus(unittest.TestCase):
    def test_split_removes_words_and_duplicates(self):
        def q(i):
            return np.full((100, 3), i, dtype="f")

        pages = [{"word" + str(i): q(i)} for i in range(4)]
        pages.append({"held": q(99)})
        pages[0]["held"] = q(5)
        pages[1]["dupe"] = q(99)
        fit, check = split(pages)
        self.assertEqual(len(fit), 4)
        self.assertEqual(check[0][0], "held")
        self.assertNotIn("held", [x[1] for x in fit])
        self.assertNotIn("dupe", [x[1] for x in fit])
        pages[2].clear()
        self.assertEqual(split(pages), ([], []))

    def test_events(self):
        pts = [dict(x=i, y=i * i, ev=e) for i, e in enumerate([0, 1, 2, 0, 1, 2])]
        q = decode(pts, [[0, 1, 2, 3, 4]])
        self.assertEqual(q[:, 2].sum(), 2)
        self.assertIsNone(decode(pts, [[-1]]))
        self.assertIsNone(decode(pts, [[6]]))

    def test_preserve_lifts(self):
        q = np.array([[0, 0, 0], [1, 1, 1], [2, 1, 0], [1, 3, 1]], dtype="f")
        out = apply(q, 100)
        np.testing.assert_array_equal(q[:, 1:], out[:, 1:])
        self.assertLess(out[1, 0], 1.32)
        torch.testing.assert_close(shape(q), shape(out))

    def test_scaffold(self):
        p = np.array([[0.0, 0.0], [1.0, 1.0]])
        q, d = scaffold([("т", [p, p[::-1]]), ("и", [p])])
        self.assertEqual(sum(d), len(q))
        self.assertEqual(q[d[0] - 1, 2], 1)
        self.assertEqual(q[:, 2].sum(), 3)

    def test_reject_leak_before_fit(self):
        with patch("training.stylus_guidance.prompt") as encode:
            with self.assertRaises(ValueError):
                guided(None, "да", [(None, "Да", None)], [("д", []), ("а", [])], 7)
            encode.assert_not_called()

    def test_constant_columns(self):
        state = learn(np.ones((8, 17)), np.zeros(8))
        self.assertEqual(state["coef"], [0] * 17)

    def test_details_do_not_connect_strokes(self):
        from training.stylus_detail import restore

        rng = np.random.default_rng(42)
        q = np.zeros((80, 3), dtype="f")
        q[:, :2] = rng.normal(0.04, 0.002, (80, 2))
        q[[19, 79], 2] = 1
        g = q.copy()
        g[39, 2] = 1
        g[:, 0] += rng.normal(0, 0.01, 80)
        a = restore(q, g, [g])
        np.testing.assert_array_equal(a[:, 2], q[:, 2])
        np.testing.assert_allclose(a[[0, 20, 40], :2], q[[0, 20, 40], :2])
        np.testing.assert_array_equal(a, restore(q, g, [g]))
        self.assertGreater(float(abs(a - q).max()), 0)
        np.testing.assert_array_equal(restore(q, g, []), q)
        with self.assertRaises(ValueError):
            restore(q, g[:-1], [g])
