import unittest

import numpy as np
import torch

from app import cursive, letter_flow, styles


class GestureTests(unittest.TestCase):
    def test_bad_samples(self):
        path = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.1, 0.1]])
        for bad in (
            {"а": [path * float("nan")]},
            {"а": [path[:1]]},
            {"а": [path.flip(0)]},
            {"а": [torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.1, 2.0]])]},
            {"аааа": [path]},
            {"б": [path]},
            {"а": [path.long()]},
        ):
            with self.assertRaises(ValueError):
                letter_flow.unpack_gestures(bad, {"а": True})

    def test_short_connection_not_whole_word(self):
        rng = np.random.default_rng(42)
        bank = {"аб": [object()]}
        self.assertEqual(letter_flow.pick_piece(bank, "аб", 0, rng), (1, None))
        self.assertEqual(letter_flow.pick_piece(bank, "абв", 0, rng)[0], 2)

    @unittest.skipUnless(styles.FLOW_PROFILE.is_file(), "private gestures")
    def test_personal_profile(self):
        st = styles.load("matvey-flow")
        self.assertTrue(st.gestures)

        def draw(seed):
            score, lines, _ = cursive.generate(
                st, "Проверим, что решение существует.", seed, 6
            )
            self.assertLess(score, 1)
            return np.vstack(lines)

        a = draw(341)
        self.assertTrue(np.isfinite(a).all())
        self.assertFalse(np.array_equal(draw(342), a))
        np.testing.assert_array_equal(a, draw(341))
