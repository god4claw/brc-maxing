import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from app import ink_reader, letter_flow, motion
from training.stroke_context import (
    fit_density,
    fit_descenders,
    fit_patterns,
    fit_proportions,
    fit_writing_rhythm,
    log_descent,
)


class WritingRhythmTests(unittest.TestCase):
    def setUp(self):
        self.line = np.array(
            [[0.0, 0.0], [0.3, -1.0], [0.8, -0.4], [1.0, 0.6], [1.3, -0.4]]
        )
        self.bank = {"а": [[self.line]]}
        self.base = dict(keys=["*"], weights=torch.zeros(1, 7), sources={"а": ["^б01"]})
        self.cadence = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

    def profile(self, **kw):
        return motion.Motion(dict(self.base, **kw), self.bank)

    def test_patterns_retain_correlated_lifts(self):
        sequences = [("аба", bits) for bits in [(1, 0), (0, 1), (0, 1)]]
        paths = fit_patterns(sequences + [("аб", [1])])
        self.assertCountEqual(paths["аба"], ["10", "01", "01"])
        self.assertNotIn("аб", paths)
        st = self.profile(patterns=paths)
        rng = np.random.default_rng(42)
        observed = set()
        for _ in range(40):
            _, prediction = st.plan(self.bank, "аба", rng)
            observed.add(tuple(prediction[1:-1, 6] > 0.45))
        self.assertEqual(observed, {(True, False), (False, True)})
        np.testing.assert_array_equal(st.predict("аба")[:, 6], 0)
        with self.assertRaises(ValueError):
            fit_patterns([("аба", [1])])

    def test_posture_is_per_document_not_word(self):
        offsets = torch.tensor(
            [[0.07, 0.04, 0.05, -0.015], [-0.07, -0.04, -0.05, 0.015]]
        )
        st = self.profile(cadence=self.cadence, documents=offsets)
        seen = set()
        for doc in range(25):
            a = st.word_cadence(1, doc, "дом")
            np.testing.assert_array_equal(a, st.word_cadence(91, doc, "окно"))
            seen.add(tuple(a))
        self.assertEqual(len(seen), 2)
        np.testing.assert_array_equal(self.cadence, [[1.0, 1.0, 0.0, 0.0]])
        old = self.profile(cadence=self.cadence)
        np.testing.assert_array_equal(old.word_cadence(1, 91, "дом"), self.cadence[0])
        self.assertEqual(old.descent("дом"), 0)

    def test_pdf_zoom_is_not_handwriting_variation(self):
        def samples(k):
            for doc, scale in [(7, 1.0), (8, 1.08)]:
                for dx in [0.92, 1.0, 1.05, 1.0, 1.03]:
                    yield doc, "дом", [k * self.line * [scale * dx, 1]], k * 0.15

        a, thresholds = fit_writing_rhythm(samples(1))
        b, floors = fit_writing_rhythm(samples(4))
        for key in ["documents", "cadence"]:
            torch.testing.assert_close(a[key], b[key])
        self.assertEqual(thresholds, floors)
        self.assertGreater(thresholds["дом"], 0.15)
        self.assertGreater(a["documents"][1, 0], a["documents"][0, 0])
        self.profile(**a)
        with self.assertRaises(ValueError):
            fit_writing_rhythm([next(samples(1))])
        for bad in [float("nan"), 0, -0.01]:
            with self.assertRaises(ValueError):
                fit_writing_rhythm([(1, "дом", [self.line], bad)] * 4)

    def test_size_and_descent_are_bounded(self):
        sizes = fit_proportions([("друг", [[5.0, 2.0]], [[4.0, 3.0]])] * 12)
        tails = fit_descenders([("друг", [-1.0], [2.0])] * 12)
        st = self.profile(cadence=self.cadence, proportions=sizes, descenders=tails)
        a = st.word_cadence(5, 99, "друг")
        self.assertTrue(1 < a[0] <= 1.2 and 0.8 <= a[1] < 1)
        self.assertTrue(-0.21 <= st.descent("друг") < 0)
        self.assertEqual(st.descent("осень"), 0)
        for v in [0, -1, float("inf")]:
            with self.assertRaises(ValueError):
                fit_proportions([("дом", [[v, 2.0]], [[2.0, 2.0]])])
        with self.assertRaises(ValueError):
            fit_descenders([("дом", [0.0], [float("nan")])])

    def test_arc_length_not_number_of_points(self):
        a, b = self.line[:2]
        extra = np.vstack([np.linspace(a, b, 40, endpoint=False), self.line[1:]])
        self.assertAlmostEqual(log_descent([self.line]), log_descent([extra * 9 + 1]))
        with self.assertRaises(ValueError):
            log_descent([np.ones((8, 2))])

    def test_repeat_spread_changes_only_the_within_document_residual(self):
        cadence = torch.tensor([[0.94, 1.05, 0.08, 0.03], [1.06, 0.95, -0.08, -0.03]])
        orig = cadence.clone()
        docs = torch.tensor([[0.02, 0.01, -0.02, 0.0]])
        baseline = self.profile(cadence=cadence, documents=docs)
        st = self.profile(
            cadence=cadence, documents=docs, repeat_gain=torch.full((4,), 0.3)
        )
        center = docs[0].numpy() + [1.0, 1.0, 0.0, 0.0]
        first = st.word_cadence(19, 5, "дом")
        again = st.word_cadence(19, 5, "дом", repeated=True)
        np.testing.assert_array_equal(
            first, baseline.word_cadence(19, 5, "дом", repeated=True)
        )
        np.testing.assert_allclose(again - center, 1.3 * (first - center), atol=1e-6)
        torch.testing.assert_close(cadence, orig)

    def test_layout_density_is_bounded_and_optional(self):
        data = {"alphabet": "дом", "weights": ink_reader.reader_net(3).state_dict()}
        self.assertIsNone(ink_reader.InkReader(data).density)
        words = [("дом", [self.line])] * 5
        profile = fit_density(words)
        reader = ink_reader.InkReader(dict(data, density=profile))
        groups = [[self.line], [self.line * [1, -1]], [self.line + 2.0]]
        self.assertEqual(len(profile["*"]), 48)
        costs = ink_reader.density_cost(reader.density, "дом", groups)
        self.assertAlmostEqual(costs[0], 0, places=5)
        self.assertGreater(costs[1], 0)
        self.assertTrue(np.all(costs <= 0.38))
        self.assertAlmostEqual(costs[2], 0, places=5)
        for t in [
            {},
            {"*": torch.tensor([0.0])},
            {"*": torch.full((48,), float("nan"))},
            {"foo": torch.zeros(48)},
        ]:
            with self.assertRaises(ValueError):
                ink_reader.InkReader(dict(data, density=t))
        with self.assertRaises(ValueError):
            fit_density([("а", [self.line])])

    def test_invalid_profiles_are_rejected(self):
        for field in [
            {"documents": torch.zeros((1, 4))},
            {"repeat_gain": torch.zeros(4), "cadence": self.cadence},
            {
                "documents": torch.zeros((1, 4)),
                "cadence": self.cadence,
                "repeat_gain": torch.ones(4),
            },
            {"cadence": self.cadence, "documents": torch.ones((2, 4))},
            {"patterns": {"абв": ["10", "12"]}},
            {"patterns": {"абв": ["10", "0"]}},
            {"cadence": self.cadence, "proportions": {"*": torch.ones(1)}},
            {
                "cadence": self.cadence,
                "descenders": {"*": torch.tensor([float("nan")])},
            },
        ]:
            with self.assertRaises(ValueError):
                self.profile(**field)

    def test_recover_rejected_batch_without_hiding_failure(self):
        st = SimpleNamespace(
            word_model=SimpleNamespace(predict=lambda *a: (None, None)),
            motion=self.profile(cadence=self.cadence),
        )
        for scores, expected in [([1.2, 1.1, 0.2], 0.2), ([1.6, 1.2, 1.35, 1.1], 1.1)]:
            with (
                patch.object(letter_flow, "compose", return_value=([self.line], 0)),
                patch.object(letter_flow.script, "evaluate", side_effect=scores),
            ):
                severity, _, _ = letter_flow.render(st, "дом", 7, 2)
            self.assertEqual(severity, expected)
