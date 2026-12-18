import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from app import letter_flow, motion, styles
from app.ink_reader import InkReader, reader_net, strip
from training.stroke_context import fit, observations


class MovementTests(unittest.TestCase):
    def setUp(self):
        self.line = np.column_stack(
            (np.linspace(-0.4, 0, 9), np.linspace(-0.32, -0.21, 9))
        )
        self.bank = {"а": [[self.line]], "аб": [[self.line]]}
        self.data = dict(
            keys=["*"],
            weights=torch.zeros(1, 7),
            sources={"а": ["^б01"], "аб": ["вг11"]},
        )

    def test_smooth_join_and_pen_lift(self):
        a = self.line
        b = a + [0.61, 0.04]
        joined = motion.stitch(a, b)
        np.testing.assert_array_equal(joined[: len(a) - 1], a[:-1])
        np.testing.assert_array_equal(joined[-len(b) + 1 :], b[1:])
        self.assertTrue((np.diff(joined[:, 0]) > 0).all())
        for bad in [b[::-1], b + [1.0, 0.0], b + [0.0, -1.0], b[:3]]:
            self.assertIsNone(motion.stitch(a, bad))

    def test_bad_checkpoint(self):
        for change in [
            {"sources": {"а": ["аб11"]}},
            {"isolated": {"а": [-1]}},
            {"isolated": {"аб": [0]}},
            {"isolated": {"а": [0]}, "sources": {"а": ["^$00"], "аб": ["вг11"]}},
            {"keys": ["a"]},
            {"cadence": torch.ones(1, 4)},
            {"weights": torch.full((1, 7), float("nan"))},
            {"sources": {"а": ["^б20"], "аб": ["вг11"]}},
        ]:
            with self.assertRaises(ValueError):
                motion.Motion({**self.data, **change}, self.bank)

    def test_word_is_composed(self):
        predictor = motion.Motion(self.data, self.bank)
        for word in ["а", "аб"]:
            plan, _ = predictor.plan(self.bank, word, np.random.default_rng(42))
            self.assertEqual(plan[0][0], 1)
            if word == "а":
                self.assertIsNone(plan[0][1])

    def test_isolated_letter_uses_only_reviewed_variants(self):
        predictor = motion.Motion({**self.data, "isolated": {"а": [0]}}, self.bank)
        rng = np.random.default_rng(42)
        choices = [predictor.plan(self.bank, "а", rng)[0][0][1] for _ in range(20)]
        self.assertTrue(any(glyph is self.bank["а"][0] for glyph in choices))
        self.assertTrue(any(glyph is None for glyph in choices))

    def test_recover_conditional_pen_lift(self):
        rows = []
        for _ in range(12):
            for word, flag in [("аб", True), ("ав", False)]:
                rows.extend(observations(word, [[self.line], [self.line]], [flag]))
        predictor = motion.Motion({**self.data, **fit(rows)}, self.bank)
        self.assertGreater(predictor.predict("аб")[1, -1], 0.8)
        self.assertLess(predictor.predict("ав")[1, -1], 0.2)
        np.testing.assert_array_equal(predictor.predict("аб")[[0, -1], -1], 0)

    def test_reader_never_promotes_a_bad_path(self):
        reader = SimpleNamespace(
            supports=lambda w: True, losses=lambda w, groups: np.array([0.3, 0.01])
        )
        style = SimpleNamespace(
            ink_reader=reader,
            word_model=SimpleNamespace(predict=lambda *a: (None, None)),
        )
        candidates = [([self.line + i], i) for i in range(3)]
        with (
            patch.object(letter_flow, "compose", side_effect=candidates),
            patch.object(letter_flow.script, "evaluate", side_effect=[0.0, 2.0, 0.2]),
        ):
            severity, paths, joins = letter_flow.render(style, "абв", 13, 3)
        self.assertEqual((severity, joins), (0.2, 2))
        np.testing.assert_array_equal(paths[0], self.line + 2)

    def test_read_only_supported_rasters(self):
        saved = reader_net(2).state_dict()
        reader = InkReader(dict(alphabet="аб", weights=saved))
        self.assertTrue(reader.supports("Абб"))
        self.assertFalse(reader.supports("абё"))
        self.assertFalse(reader.supports("а" * 12))
        self.assertFalse(reader.supports("а"))
        self.assertEqual(strip([self.line], 3).shape, (32, 48))
        score = reader.losses("Абб", [[self.line], [self.line]])
        self.assertTrue(np.isfinite(score).all())
        self.assertAlmostEqual(*score)
        saved["1.running_var"].fill_(-1.0)
        with self.assertRaises(ValueError):
            InkReader(dict(alphabet="аб", weights=saved))

    @unittest.skipUnless(styles.MOTION_PROFILE.is_file(), "private weights")
    def test_personal_profile(self):
        profile = styles.load("matvey-motion")
        self.assertIsNotNone(profile.ink_reader)
        self.assertAlmostEqual(profile.pen_width, 1.65, places=5)
        for word in ["Пусть", "из-за", "решение,", "чётной", "последовательность"]:
            a = letter_flow.render(profile, word, 203, 6)
            b = letter_flow.render(profile, word, 203, 6)
            np.testing.assert_array_equal(np.vstack(a[1]), np.vstack(b[1]))
            self.assertLess(a[0], 1.0)
