import unittest

import numpy as np
import torch

from app import cursive, styles, pen


class PrivateStyleTests(unittest.TestCase):
    def test_calibration(self):
        self.assertEqual(cursive.calibration(None), (0.085, 0.0, 1.0, 0.24, 1.0))
        data = torch.tensor([0.0, 0.0, 1.0, 0.5, 0.75])
        self.assertEqual(cursive.calibration(data), tuple(data.tolist()))
        for invalid in [data[:4], data.long(), data * 5, data * float("nan")]:
            with self.assertRaises(ValueError):
                cursive.calibration(invalid)

    def test_illegal_bank(self):
        for bad in [torch.zeros(3, 5), torch.full((1, 2, 2), float("nan"))]:
            with self.assertRaises(ValueError):
                cursive.decode({"а": [[(1, 0), (0, 1)]]}, {"а": bad})

    def test_context_boundary(self):
        atlas = {"а": [[(0.0, 0.0), (1.0, 1.0)]]}
        bank = cursive.decode(atlas, {"аа": torch.zeros(1, 4, 2)})
        self.assertEqual(len(bank["аа"][0]), 2)
        ctx = cursive.contexts(atlas, bank)
        self.assertIn(("", "а", "а"), ctx)
        self.assertIn(("а", "а", ""), ctx)

    @unittest.skipUnless("matvey" in styles.MODELS, "local adapter")
    def test_local_inference(self):
        style = styles.load("matvey")
        self.assertGreater(len(style.forms), 0)
        for word in [next(iter(style.forms)), "перестановка", "Явление,", "2026"]:

            def sample(seed):
                return np.concatenate(pen.Writer(style, seed, 2).prose(word)[0])

            self.assertTrue(np.isfinite(sample(77)).all())
            np.testing.assert_array_equal(sample(88), sample(88))
            self.assertFalse(np.array_equal(sample(77), sample(88)))


class OffsetTests(unittest.TestCase):
    def setUp(self):
        self.rows = np.array(
            [[1073, 1, 0, 0], [1073, 0, 1, 0], [1072, 1, 0, 0], [1072, 0, 1, 0]]
        )
        self.atlas = styles.unpack(torch.tensor(self.rows))
        self.w = np.zeros((7, 4, 2), np.float32)

    def decode(self, w):
        return cursive.StrokeOffsets(w, self.rows, self.atlas, (0, 0, 1, 0, 1))

    def test_offsets_follow_character_and_boundary(self):
        self.w[0, 0, 1] = 0.2
        self.w[2, 0, 1] = 0.05
        self.w[4, 0, 0] = -0.03
        obj = self.decode(self.w)
        before = obj.apply(self.atlas["б"], "а", "б", "")
        after = obj.apply(self.atlas["б"], "", "б", "а")
        np.testing.assert_allclose(before[0][0], [-0.03, 0.25])
        np.testing.assert_allclose(after[0][0], [0, 0.2])
        self.assertEqual(self.atlas["б"][0][0], (0, 0))
        self.assertEqual(obj.bounds["б"], (0, 1))

    def test_bad_offsets(self):
        for bad in [
            self.w[1:],
            self.w[:, :2],
            self.w.astype(float),
            self.w + np.nan,
            self.w + 0.1,
        ]:
            with self.assertRaises(ValueError):
                self.decode(bad)
