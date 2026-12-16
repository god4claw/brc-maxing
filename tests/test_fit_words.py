import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import torch

from training.fit_words import observations, train_words


class WordFitTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.manifest = Path(temp.name) / "words.json"
        image = np.full((28, 30), 255, np.uint8)
        image[3:16, 3:6] = 0
        image[5:13, 16:19] = 0
        self.manifest.with_suffix(".png").write_bytes(
            cv2.imencode(".png", image)[1].tobytes()
        )
        self.row = ["words.png", "ав", 16, 14, [0, 12, 26], 14]

    def read(self, row):
        self.manifest.write_text(json.dumps([row]), encoding="utf-8")
        return list(observations(self.manifest))

    def test_only_observed_controls_change(self):
        records = self.read(self.row)
        self.assertEqual(records[0][0], 1)
        self.assertAlmostEqual(records[0][2][:, 0].max(), 18 / 14)
        # Different numbers of control points, including a two-point stroke.
        raw = torch.tensor(
            [
                [ord(c), int(i == 0), i * 0.4, -1.0 + i * 0.6]
                for c, k in zip("авг", [2, 5, 3])
                for i in range(k)
            ]
        )
        before = raw.clone()
        result = train_words(raw, records, steps=2)
        self.assertTrue(torch.equal(before, raw))
        self.assertTrue(torch.equal(result[:, :2], before[:, :2]))
        self.assertTrue(torch.equal(result[-3:], before[-3:]))
        self.assertTrue(torch.isfinite(result).all())
        self.assertFalse(torch.equal(result, before))

    def test_invalid_mask_or_pitch(self):
        for row in [
            self.row[:-1] + [0],
            self.row[:4] + [[0, 19, 25], 14],
            self.row + [-1],
        ]:
            with self.assertRaises(ValueError):
                self.read(row)
