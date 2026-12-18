import unittest

import torch

from training.stylus_minutes import clip_rows, error, pack
from training.stylus_minutes_study import prefer
from training.stylus_shrink import shrink


class MinutesTests(unittest.TestCase):
    def test_padding_and_batch_do_not_change_loss(self):
        def word(n):
            return torch.ones(1, n, 3), {"mask": torch.ones(1, n, dtype=torch.bool)}

        x, c = pack([word(2), word(4)])
        self.assertEqual(c["mask"].tolist(), [[True, True, False, False], [True] * 4])
        xy = torch.zeros_like(x[:, :, :2])
        lift = torch.zeros_like(x[:, :, 2])
        xy[0, 2:] = 500
        lift[0, 2:] = 500
        actual = error(x, xy, lift, c["mask"])
        for j, n in enumerate([2, 4]):
            pieces = [a[j : j + 1, :n] for a in [x, xy, lift, c["mask"]]]
            torch.testing.assert_close(error(*pieces), actual[j : j + 1])

    def test_velocity_ignores_pen_up_jump(self):
        x = torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]])
        a = torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])
        mask = torch.ones(1, 2, dtype=torch.bool)
        lift = torch.zeros(1, 2)

        def diff():
            return (error(x, a, lift, mask) - error(x, a.abs(), lift, mask)).item()

        self.assertEqual(diff(), 0)
        x[0, 0, 2] = -1
        self.assertGreater(diff(), 0)

    def test_gradients_clipped_per_writer(self):
        a, b = torch.zeros(2, 1), torch.zeros(2, 1, 1)
        a.grad = torch.tensor([[3.0], [0.01]])
        b.grad = torch.tensor([[[4.0]], [[0.02]]])
        clip_rows([a, b])
        torch.testing.assert_close(a.grad[:, 0], torch.tensor([0.06, 0.01]))
        torch.testing.assert_close(b.grad[:, 0, 0], torch.tensor([0.08, 0.02]))

    def test_two_ocr_probes_and_margin(self):
        old = dict(cer=0.3, retime=0.2, cost=1.0)
        self.assertFalse(prefer(old, dict(old, cer=0.4, cost=0)))
        self.assertFalse(prefer(old, dict(old, cer=0, retime=0.21)))
        self.assertFalse(prefer(old, dict(old, cost=0.8)))
        self.assertTrue(prefer(old, dict(old, cost=0.79)))
        self.assertTrue(prefer(old, dict(old, cer=0)))

    def test_trust_region(self):
        base = {
            k: torch.zeros(1)
            for k in ("count", "semb", "orientation", "embedding", "keys", "delta")
        }
        tuned = dict(base, keys=torch.tensor([10.0]), delta=torch.tensor([5.0]))
        for n in (0, 10, 100):
            s = shrink(base, tuned, n)
            self.assertAlmostEqual(s["keys"].item(), n / 10)
            self.assertAlmostEqual(s["delta"].item(), n / 20)
        self.assertEqual(base["keys"].item(), 0)
        for k in ("semb", "embedding", "count", "orientation"):
            with self.assertRaises(ValueError):
                shrink(base, dict(tuned, **{k: torch.ones(1)}), 10)
        with self.assertRaises(ValueError):
            shrink(base, tuned, 101)
        with self.assertRaises(ValueError):
            shrink(base, dict(tuned, keys=torch.tensor([float("nan")])), 10)

    def test_validation_groups_by_word(self):
        from training.stylus_personal import split
        import numpy as np

        rows = [("aa" + chr(97 + i), np.array([i])) for i in range(24)]
        train, test = split(rows)
        self.assertEqual(len(train), 18)
        self.assertEqual(len(test), 6)
        self.assertFalse(set(dict(train)) & set(dict(test)))
        self.assertEqual(list(dict(test)), list(dict(split(rows[::-1])[1])))
        for duplicate in [(rows[0][0], np.array([24])), ("zzz", rows[0][1])]:
            with self.assertRaises(ValueError):
                split(rows + [duplicate])

    def test_profile_requires_a_geometry_gain_and_legibility(self):
        from training.stylus_personal import decision

        base = [1, 0.2, 0.4, 0.1, 0.75, 0.1, 0.1, 0.05, 1, 0.1, 0.1]
        other = [1, 0.19, 0.4, 0.1, 0.75, 0.1, 0.1, 0.05, 1, 0.1, 0.1]

        def decide(x):
            return decision({"base": [base], "early": [x]})[0]

        self.assertEqual(decide(base), "base")
        self.assertEqual(decide(other), "early")
        for i in (0, 4, 5, 6, 7):
            x = other.copy()
            x[i] += -0.01 if i == 4 else 0.01
            self.assertEqual(decide(x), "base")

    def test_only_outer_dollar_tokens_on_english_words_are_special(self):
        from training.stylus_reading import classify
        from training.stylus_personal import check_selected
        from unittest.mock import Mock
        import numpy as np

        self.assertEqual(classify("think", "think"), "exact")
        for read in ("$think", "think$", "$think$"):
            self.assertEqual(classify("think", read), "edge")
        for word, read in [
            ("think", "th$ink"),
            ("think", "$th1nk$"),
            ("cost", "co$t"),
            ("x+1", "$x+1$"),
            ("ток", "$ток$"),
            ("supply", "suply"),
        ]:
            self.assertEqual(classify(word, read), "review")
        model = Mock()
        model.read.side_effect = ["$think$", "thiuk"]
        scores = dict(cer=0.4, retime=0.2)
        self.assertEqual(
            check_selected(model, np.zeros((3, 3)), "think", scores), (0, 0.2)
        )
        self.assertEqual(scores["cer"], 0.4)
