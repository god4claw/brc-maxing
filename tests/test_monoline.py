import ctypes
import unittest
from unittest.mock import patch

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw
import torch

from app import document, nib, styles


class MonolineTests(unittest.TestCase):
    def test_smoothing_preserves_endpoints_turns_and_dots(self):
        points = np.column_stack((np.arange(21), 0.1 * (-1.0) ** np.arange(21)))
        result = nib.centerline(points, 1.65)
        np.testing.assert_array_equal(result[[0, -1]], points[[0, -1]])
        self.assertLess(result[2:-2, 1].std(), 0.06)
        corner = [[0, 0], [1, 1], [2, 2], [3, 3], [4, 2], [5, 1], [6, 0]]
        np.testing.assert_allclose(nib.centerline(corner, 1.65), corner)
        np.testing.assert_array_equal(nib.centerline([[1, 2], [1, 2]], 1.65), [[1, 2]])

    def test_pen_width_checked_at_load(self):
        for width in [
            torch.tensor(float("nan")),
            torch.tensor([1.65]),
            torch.tensor(4.0),
            1.65,
        ]:
            with patch.object(styles.torch, "load", return_value={"pen_width": width}):
                with self.assertRaisesRegex(ValueError, "толщина"):
                    styles.Style("unused", "matvey")

    def test_pdf_single_stroked_path(self):
        strokes = [
            [[20, 20], [20, 110]],
            [[40, 110], [40, 20]],
            [[80, 50]],
            [[10, 130], [55, 130]],
        ]
        for size in ["letter", "a4", "a5"]:
            data = document.pdf(
                [strokes], paper="plain", outlines=True, size=size, pen_width=1.65
            )
            with pdfium.PdfDocument(data) as doc:
                page = doc[0]
                (obj,) = list(page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH]))
                w, f, s = ctypes.c_float(), ctypes.c_int(), ctypes.c_int()
                self.assertTrue(raw.FPDFPageObj_GetStrokeWidth(obj, ctypes.byref(w)))
                self.assertTrue(
                    raw.FPDFPath_GetDrawMode(obj, ctypes.byref(f), ctypes.byref(s))
                )
                self.assertAlmostEqual(w.value, 1.65, 5)
                self.assertEqual((f.value, s.value), (0, 1))
                self.assertEqual(raw.FPDFPageObj_GetLineCap(obj), 1)
                self.assertEqual(raw.FPDFPageObj_GetLineJoin(obj), 1)
