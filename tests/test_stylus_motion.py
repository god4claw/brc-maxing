import unittest
from unittest.mock import Mock
import numpy as np
from training.stylus_motion import (
    context,
    measures,
    reshape,
    guard,
    matrices,
    Personal,
    train_prior,
    equal_arc,
)
from training.stylus_steady import steady
from training.stylus_events import inspect


def sample():
    t = np.linspace(0, 4, 121)
    xy = np.c_[t, np.sin(t * 5) + 0.003 * (-1) ** np.arange(len(t))]
    q = np.c_[np.diff(xy, axis=0, prepend=[[0, 0]]), np.zeros(len(t))]
    q[[45, -1], 2] = 1
    return q


class TabletMotionTest(unittest.TestCase):
    def test_order(self):
        self.assertFalse(np.array_equal(context("agta"), context("atga")))
        with self.assertRaises(ValueError):
            context("тест")

    def test_pen(self):
        q = sample()
        self.assertEqual(len(equal_arc(q)), 2)
        b = q.copy()
        b[:, :2] *= 2
        b[0, :2] += [8, -1]
        np.testing.assert_allclose(measures(q, "ink"), measures(b, "ink"), atol=1e-8)
        b[:, :2] = 0
        with self.assertRaises(ValueError):
            measures(b, "ink")

    def test_personal(self):
        q = sample()
        stats = matrices([("ink", q), ("form", q)])
        prior = train_prior([stats])
        person = Personal.from_stats(stats, prior)
        target = person.predict("word")
        self.assertTrue(np.isfinite(target).all())
        target[2:7] = [0.03, 0.04, 0.05, 0.06, 0.98]
        new = reshape(q, "word", target, 0.85)
        np.testing.assert_array_equal(q[:, 2], new[:, 2])
        order = np.argsort(q[:, 1].cumsum())
        self.assertTrue(np.all(np.diff(new[:, 1].cumsum()[order]) >= -1e-7))

    def test_no_oversmoothing(self):
        q = sample()
        np.testing.assert_array_equal(steady(q, "ink", 2), q)
        b = steady(q, "ink", 0)
        np.testing.assert_array_equal(b[:, 2], q[:, 2])
        offsets = (b[:, :2] - q[:, :2]).cumsum(0)
        np.testing.assert_allclose(offsets[[0, 45, 46, -1]], 0, atol=1e-9)
        self.assertLessEqual(
            np.linalg.norm(offsets, axis=1).max(),
            0.004 * np.ptp(q[:, 1].cumsum()) + 1e-9,
        )
        self.assertLess(measures(b, "ink")[9], measures(q, "ink")[9])
        corners = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 1]], float
        )
        np.testing.assert_array_equal(steady(corners, "ink", 0), corners)

    def test_speed_check(self):
        q = sample()
        model = Mock(stoi={"a": 1})
        valid = [1] * 3
        model._read.return_value = [valid, valid, [1], valid, [1], valid]
        r = guard(model, "aaa", {"old": q, "speed": q * 2, "direct": q * 3})
        self.assertTrue(r["old"][-1])
        for k in ("speed", "direct"):
            self.assertIs(r[k][0], q)
            self.assertFalse(r[k][-1])

    def test_time_and_lifts(self):
        points = [dict(x=i, y=i, ts=17 * i, ev=e) for i, e in enumerate([0, 2, 0, 2])]
        self.assertEqual(inspect(points, {"ranges": [[0, 1], [2, 3]]}), [])
