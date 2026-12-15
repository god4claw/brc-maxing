from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
import pypdfium2 as pdfium
from app import cli, ink, nib, pen, transfer


class InkQuality(TestCase):
    def test_photo_weight_and_wide_lines(self):
        def sample(width):
            a = np.full((62, 580), 255, np.uint8)
            cv2.putText(
                a,
                "Handwriting 2026",
                (18, 44),
                cv2.FONT_HERSHEY_SCRIPT_SIMPLEX,
                1.65,
                20,
                width,
                cv2.LINE_AA,
            )
            return a

        thin, bold = sample(1), sample(4)
        self.assertLess(
            nib.weight([nib.measure(thin)]), nib.weight([nib.measure(bold)])
        )
        self.assertEqual(nib.weight([nib.measure(thin * 0)]), 1)
        raw = cv2.imencode(".png", np.vstack([thin, bold]))[1].tobytes()
        crops, metrics = ink.scan(raw)
        self.assertEqual((len(crops), metrics["rows"]), (2, 2))
        self.assertEqual(
            pen.select(nib.References([(np.ones((50, 3)), "слова")], 1.14)).weight, 1.14
        )

    def test_three_lines_in_a_wide_photo_keep_their_ascenders(self):
        image = np.full((300, 1600), 255, np.uint8)
        for y in (50, 150, 250):
            for x in range(90, 1480, 36):
                cv2.ellipse(image, (x, y), (11, 12), 0, 0, 360, 0, 3)
            cv2.line(image, (245, y - 34), (245, y), 0, 3)
        crops, metrics = ink.scan(cv2.imencode(".png", image)[1].tobytes())
        self.assertEqual(metrics["rows"], 3)
        self.assertEqual(len(crops), 3)
        for c in crops:
            self.assertGreaterEqual(c.shape[0], 70)
            self.assertGreater(np.count_nonzero(c[:, 245] < 30), 30)

    def test_caps_turnarounds_and_dots(self):
        for path in [[[0, 0], [10, 0]], [[1, 1], [1, 1]], [[0, 0], [5, 0], [0, 0]]]:
            ring = nib.outline(path)
            self.assertTrue(np.all(np.isfinite(ring)))
            self.assertGreater(
                cv2.contourArea(ring.astype(np.float32), oriented=True), 0
            )
        self.assertGreater(nib.outline([[0, 0], [10, 0]])[:, 0].max(), 10)

    def test_direction_discards_lifts(self):
        q = np.tile([1.0, 0.0, 0.0], (70, 1))
        q[5, 2] = 1
        q[6, :2] = [0, 100]
        h = transfer.directions(q)
        self.assertEqual(h[0], 1)
        self.assertIsNone(transfer.directions(q[:10]))

    def test_two_colors_share_one_generation(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "page.pdf"
            second = out.with_suffix(".black.pdf")
            blue = out.with_suffix(".preview.pdf")
            black = second.with_suffix(".preview.pdf")
            argv = [
                "brc",
                "render",
                str(out),
                "--paper",
                "plain",
                "--literal",
                "Проверка",
                "--fragment",
                __file__,
                "--ink",
                "blue",
                "--both-inks",
            ]

            def generate(*args, on_page, paper):
                pages = [[[[10, 10], [150, 10], [150, 50], [10, 50]]]] * 3
                on_page(pages[:2])
                self.assertTrue(blue.exists() and black.exists())
                self.assertFalse(out.exists() or second.exists())
                return pages, [], {"format": "outlines"}

            with (
                patch("sys.argv", argv),
                patch.object(
                    pen, "fragment", return_value=[(np.ones((50, 3)), "слова")]
                ),
                patch.object(pen, "generate", side_effect=generate) as gen,
            ):
                black.write_bytes(b"keep")
                with self.assertRaises(ValueError):
                    cli.cli()
                gen.assert_not_called()
                self.assertEqual(black.read_bytes(), b"keep")
                black.unlink()
                meta = cli.cli()
                gen.assert_called_once()
            self.assertEqual(meta["alternate"]["ink"], "black")

            def raster(path, n):
                with pdfium.PdfDocument(str(path)) as doc:
                    self.assertEqual(len(doc), n)
                    return np.array(doc[0].render().to_pil())

            a, b = raster(out, 3), raster(second, 3)
            np.testing.assert_array_equal(a, raster(blue, 2))
            np.testing.assert_array_equal(b, raster(black, 2))
            np.testing.assert_array_equal(a[:, :, 0] < 130, b[:, :, 0] < 130)
            self.assertGreater(a[:, :, 2].min(), b[:, :, 2].min())
