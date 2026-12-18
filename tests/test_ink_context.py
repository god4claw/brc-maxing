import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

from app import styles
from app.ink_context import adjust, SIZE
from training.fit_ink_context import fit_rows, fit_words


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.paths = [
            np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]),
            np.array([[2.0, 0.0], [2.4, 0.4], [3.0, 1.0]]),
        ]

    def test_bounds_and_join(self):
        old = np.concatenate(self.paths)
        w = np.ones(SIZE) * 1.5
        a, b = adjust(self.paths, "слово", 0.2, 0.4, w)
        np.testing.assert_array_equal(a[-1], b[0])
        xy = np.concatenate([a, b])
        self.assertTrue((np.diff(xy[:, 0]) >= 0).all())
        self.assertLess(np.ptp(xy[:, 0]), 3 * 1.16)
        np.testing.assert_array_equal(old, np.concatenate(self.paths))

    def test_preserve_other_tokens(self):
        for token in ("№", "x", "42", "да", "x+2", "ответ."):
            self.assertIs(
                adjust(self.paths, token, 0.3, 0.6, np.zeros(SIZE)), self.paths
            )

    def test_fit(self):
        x = np.zeros((40, SIZE[0]))
        x[:, 0] = 1
        y = np.full((40, 8), 0.07)
        y[0] = 100.0
        coef = fit_words(x, y, 18, 1.0)
        self.assertTrue(np.all(abs(coef[0] - 0.07) < 0.01))
        self.assertTrue(np.all(coef[18:] == 0))
        page = dict(
            rows=[[2], [4], [6]],
            gaps=[[0.2, 0.3, 0, 1.8], [0.5, 0.3, 0, 1.6], [0.9, 0.3, 0, 1.3]],
        )
        gap, pitch = fit_rows([page], 2.1)
        self.assertLess(gap[0], 0)
        self.assertAlmostEqual(pitch, 2)

    def test_loader(self):
        data = torch.load(styles.MODELS["georg"], map_location="cpu", weights_only=True)
        data["grid_context"] = torch.zeros(SIZE)
        with TemporaryDirectory() as folder:
            f = Path(folder) / "model.pt"
            for bad in (None, torch.tensor([[0.0, float("nan")]]), torch.ones(2)):
                data["gap_context"] = bad
                torch.save(data, f)
                with self.assertRaises(ValueError):
                    styles.Style(f, "test")
            data["gap_context"] = torch.zeros(1, 2)
            torch.save(data, f)
            self.assertEqual(styles.Style(f, "test").grid_context.shape, SIZE)
