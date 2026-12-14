from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app import cli, document, pen


class Readability(TestCase):
    def writer(self, errors):
        w = object.__new__(pen.Writer)
        w.calls = 0
        w.metrics = []
        w._trial = Mock(side_effect=lambda s, k: (None, {}, dict(error=0)))
        w._proof = Mock(
            side_effect=[
                (np.array([[float(i), 0.0], [1.0, 1.0]]), np.array([0, 1]), e, e)
                for i, e in enumerate(errors)
            ]
        )
        return w

    def test_only_retry_until_match(self):
        w = self.writer([0.4, 0, 0])
        paths, warn = w.prose("текст")
        self.assertFalse(warn)
        self.assertEqual(paths[0][0, 0], 1)
        self.assertTrue(w.metrics[0]["repaired"])
        self.assertEqual(w.metrics[0]["retries"], 1)
        w.prose("слово")
        self.assertEqual(w.calls, 2)
        self.assertEqual(w.metrics[1]["retries"], 0)
        self.assertEqual(w._trial.call_count, 3)

    def test_keep_best_flag_unresolved(self):
        w = self.writer([0.4, 0.1, 0.3])
        paths, warn = w.prose("слово")
        self.assertTrue(warn)
        self.assertEqual(paths[0][0, 0], 1)
        self.assertEqual(w.metrics[0]["retries"], 2)
        self.assertFalse(w.metrics[0]["repaired"])

    def test_line_map_survives_page_break(self):
        with patch.object(pen, "Writer") as fake:
            w = fake.return_value
            w.rng = np.random.default_rng(42)
            w.refs = w.metrics = []
            w.part.return_value = ([np.array([[1.0, 0.0], [3.0, 1.0]])], True)
            pages, warnings, r = pen.generate(
                "Текст\n---\nСлово", [], lambda _: None, 42
            )
        self.assertEqual(warnings, [1, 3])
        self.assertEqual(len(pages), 2)
        self.assertEqual(r["proof_rows"][-1], dict(line=3, page=2, start=0, end=1))

    def test_render_exact_page_for_skill(self):
        with TemporaryDirectory() as d:
            src = Path(d) / "doc.pdf"
            folder = Path(d) / "visual"
            src.write_bytes(document.pdf([[], []]))
            with self.assertRaises(ValueError):
                cli.review(src, folder, 3)
            result = cli.review(src, folder, 2)
            self.assertEqual(len(result["images"]), 1)
            with Image.open(result["images"][0]) as im:
                self.assertAlmostEqual(im.height, 2160, delta=1)
            with self.assertRaises(FileExistsError):
                cli.review(src, folder, 1)
