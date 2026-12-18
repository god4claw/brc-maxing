import unittest
from types import SimpleNamespace
import numpy as np
import torch

from app import pen, styles
from app.word_pairs import WordPairs


class WordPairTests(unittest.TestCase):
    def setUp(self):
        self.reader = SimpleNamespace(supports=lambda w: w == "тест")
        x = torch.linspace(0, 4, 100)
        t = torch.stack([x == 0, x, torch.sin(3 * x)], 1)
        self.pack = {"aspect": 0.6, "samples": [t, t.clone()]}
        self.model = WordPairs({"тест": self.pack}, self.reader)

    def test_bad_path_rejected(self):
        for i, v in [(0, 2.0), (1, 8.0), (2, float("nan"))]:
            p = self.pack["samples"][0].clone()
            p[5, i] = v
            with self.assertRaises(ValueError):
                WordPairs({"тест": dict(self.pack, samples=[p, p])}, self.reader)

    def test_draw_has_repeatable_smooth_variation(self):
        ps = self.model.words["тест"][1][0]
        before = ps[0].copy()

        def render(seed):
            return self.model.draw("тест", ps, seed, [1, 1, 0, 0])[0]

        a = render(11)
        np.testing.assert_array_equal(a, render(11))
        np.testing.assert_array_equal(ps[0], before)
        self.assertFalse(np.allclose(a, render(12)))
        self.assertLess(np.linalg.norm(np.diff(a, axis=0), axis=1).max(), 0.2)

    def test_original_wins_tie_and_reading_guard(self):
        p = self.model.words["тест"][1][0]
        losses = self.model.adjust(
            "тест", [p, p, p], np.array([0.3, 0.3, 0.1]), np.array([0.0, 0.0, 0.3]), 1
        )
        self.assertEqual(losses.argmin(), 0)
        self.assertTrue(np.isinf(losses[-1]))

    @unittest.skipUnless(
        styles.PAIR_PROFILE.is_file() and styles.MOTION_PROFILE.is_file(),
        "local models",
    )
    def test_control_unchanged_for_unseen_and_single_attempt(self):
        a, b = map(styles.load, ("matvey-motion", "matvey-pairs"))
        for token, n in [("непрерывность", 6), ("имеем", 1), ("123", 6)]:
            p, old = pen.Writer(a, 44, n).prose(token)
            q, new = pen.Writer(b, 44, n).prose(token)
            self.assertEqual(old, new)
            self.assertEqual(len(p), len(q))
            for x, y in zip(p, q):
                np.testing.assert_array_equal(x, y)
