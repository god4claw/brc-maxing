import unittest
from unittest.mock import Mock

import numpy as np
import torch

from app import pen
from app.numero import Numero


def samples():
    t = np.linspace(0, 1, 40)
    return torch.tensor(
        np.stack(
            [
                np.r_[
                    w,
                    0.7,
                    0.3,
                    0.05,
                    19,
                    3,
                    0.7,
                    0.9,
                    np.stack([t, 1 - t], axis=1).ravel(),
                ]
                for w in [0.65, 0.8, 1.0]
            ]
        )
    )


class NumeroTests(unittest.TestCase):
    def test_bad_positions_and_paths(self):
        self.assertIsNone(Numero.unpack(None))
        for bad in [None, 0, 1, 4, 8]:
            data = samples()
            if bad is None:
                data = data[:1]
            elif bad == 8:
                data[1, 8:] = 0
            else:
                data[0, bad] = float("nan") if not bad else 200.0
            with self.assertRaises(ValueError):
                Numero.unpack(data)

    def test_seed_local_and_no_repeated_source(self):
        a, b = [Numero(Numero.unpack(samples())) for _ in range(2)]
        u, v = [np.random.default_rng(42) for _ in range(2)]
        for _ in range(15):
            old = a.last
            first = a.draw(u)
            self.assertNotEqual(old, a.last)
            np.testing.assert_array_equal(first.sign, b.draw(v).sign)
            self.assertLess(first.sign[0, 0], first.sign[-1, 0])
            self.assertGreater(first.sign[0, 1], first.sign[-1, 1])

    def test_decimal_and_simple_numbers_keep_original_digits(self):
        for text, digits in [("№ 3", "3"), ("№42", "42"), ("№ 62.5.", "62.5")]:
            w = object.__new__(pen.Writer)
            w.writer = Mock()
            w.writer.compose.return_value = ([[[0.0, 0.0], [0.2, 1.0]]], [])
            w.rng = np.random.default_rng(12)
            w.number_rng = np.random.default_rng(4)
            w.numero = Numero(Numero.unpack(samples()))
            paths, warning = w.part(False, text)
            w.writer.compose.assert_called_once_with(digits, w.rng)
            self.assertFalse(warning)
            self.assertEqual(len(paths), 2 + int(text.endswith(".")))
            self.assertLess(paths[0][:, 0].max(), paths[1][:, 0].min())
            self.assertAlmostEqual(np.ptp(paths[0][:, 1]) / np.ptp(paths[1][:, 1]), 0.7)

    def test_alignment_preserves_shapes_and_visible_gap(self):
        heading = Numero(Numero.unpack(samples())).draw(np.random.default_rng(42))
        digits = [np.array([[0.0, 0.0], [0.3, -1.0], [0.3, 0.1]])]
        old = heading.attach(digits)
        new = heading.attach(digits, np.array([-0.15, 0.05, 0.35]))
        for source, target in zip(old, new, strict=True):
            np.testing.assert_allclose(
                np.diff(source, axis=0), np.diff(target, axis=0), atol=1e-12
            )
        self.assertAlmostEqual(new[0][0, 1] - old[0][0, 1], 0.055)
        self.assertGreaterEqual(new[1][:, 0].min() - new[0][:, 0].max(), 0.16)
        np.testing.assert_array_equal(heading.attach(digits)[0], old[0])

    def test_invalid_alignment(self):
        self.assertIsNone(Numero.unpack_alignment(None))
        for value in (
            torch.zeros(3, 3),
            torch.full((3, 3), float("nan")),
            torch.ones(2, 3),
            torch.ones(3, 3),
        ):
            with self.assertRaises(ValueError):
                Numero.unpack_alignment(value)
