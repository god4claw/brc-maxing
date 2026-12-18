import unittest
from unittest.mock import patch

import numpy as np
import torch

from app import cursive, styles, word_model
from training.synthesis_metrics import energy, pooled_distance


class DistributionTests(unittest.TestCase):
    def test_text_swap(self):
        real = np.array([[1.0], [3.0]])
        samples = np.repeat(real[:, None, :], 3, axis=1)
        swapped = samples[::-1]
        self.assertEqual(pooled_distance(real, swapped, np.ones(2), np.ones((2, 3))), 0)
        np.testing.assert_array_equal(energy(real, samples)[0], [0, 0])
        np.testing.assert_array_equal(energy(real, swapped)[0], [2, 2])

    def test_spread_and_input(self):
        values = energy([[0]], [[[0], [2]]])
        np.testing.assert_allclose(np.array(values).ravel(), [0, 1, 2])
        for bad in ([[[1]]], [[[0], [np.nan]]], [[[0, 1], [1, 0]]]):
            with self.assertRaises(ValueError):
                energy([[0]], bad)


class WordTests(unittest.TestCase):
    def test_restore(self):
        for state in ({}, {"a": torch.tensor(float("nan"))}, {"b": []}):
            with self.assertRaises(ValueError):
                word_model._restore(4, "local", state)

    def test_gap(self):
        rng = np.random.default_rng(6)
        a = np.array([[-0.2, 0], [0.0, 0.0]])
        b = a + [0.4, -0.1]
        self.assertIs(word_model.bridge(a, b + 1, rng), a)
        joined = word_model.bridge(a, b, rng)
        self.assertTrue(np.isfinite(joined).all())
        np.testing.assert_allclose(joined[-1], b[0])
        np.testing.assert_allclose(joined[:2], a)

    @unittest.skipUnless(styles.WORD_PROFILE.is_file(), "private weights")
    def test_predict(self):
        st = styles.load("matvey-word")
        predict = st.word_model.predict
        a, b = predict(st, "значит", 7)
        x, y = predict(st, "значит", 7)
        np.testing.assert_array_equal(a, x)
        np.testing.assert_array_equal(b, y)
        self.assertFalse(np.array_equal(b, predict(st, "значит", 8)[1]))
        for w in ["а" * 17, "123", "я", "ab"]:
            self.assertEqual(predict(st, w, 7), (None, None))
        with patch("app.script.evaluate", side_effect=[1.2, 0.1]):
            self.assertEqual(cursive.generate(st, "значит", 7, 6)[0], 0.1)
