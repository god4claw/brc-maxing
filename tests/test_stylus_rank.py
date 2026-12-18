import unittest

import numpy as np

from training.stylus_candidates import holdout
from training.stylus_rank import choose, design, lifts, tune
from training.stylus_rank_study import position


def path(n):
    q = np.zeros((20, 3), dtype="f")
    q[:, 0] = 1
    q[:n, 2] = 1
    q[-1, 2] = 1
    return q


class PenSelection(unittest.TestCase):
    def test_isolated_new_query(self):
        page = {"book": path(1), "alias": path(2), "fresh": path(3), "other": path(3)}
        out = holdout(page, ["book"], [path(2).tobytes()])
        self.assertEqual(len(out), 1)
        self.assertTrue(set(out) <= {"fresh", "other"})

    def test_terminal_marker_and_lift_positions(self):
        a, b = path(1), path(1)
        b[0, 2] = 0
        b[15, 2] = 1
        self.assertEqual(lifts(a), 1)
        self.assertEqual(lifts(path(0)), 0)
        self.assertGreater(np.mean(abs(position(a) - position(b))), 0)

    def test_both_recognition_probes_must_pass(self):
        item = dict(
            base=0,
            personal=1.0,
            lifts=[4, 1, 1, 2],
            motion=[0] * 4,
            cer=[0, 0.1, 0, 0],
            retime=[0, 0, 0.1, 0],
            cos=[0] * 4,
        )
        self.assertEqual(choose(item, "personal", 0, 0), 3)
        self.assertEqual(choose(item, "personal", 0, 2), 0)
        item["retime"][2] = 0
        self.assertEqual(choose(item, "personal", 0, 0), 2)

    def test_pooled_prior_excludes_writer_in_validation(self):
        writers = [design([("one", path(i)), ("two", path(i + 1))]) for i in [1, 2, 3]]
        fit = tune(writers)
        self.assertTrue(np.isfinite(fit["prior"]).all())
        self.assertEqual(len(fit["prior"]), 28)
        self.assertEqual(len(fit["loo"]), 5)
