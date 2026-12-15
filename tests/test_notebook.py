from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
from PIL import Image

from training.notebook import extract, ink_mask


class Notebook(TestCase):
    def test_grid_margin_shadow_and_blue_pen(self):
        page = np.full((320, 480, 3), 250, dtype=np.uint8)
        page[::24, :] = page[:, ::24] = (186, 208, 236)
        page[:, 60:62] = (230, 120, 115)
        marks = np.zeros(page.shape[:2], dtype=bool)
        marks[120:122, 35:420] = True  # fraction on top of a grid line
        marks[50:180, 96] = True
        marks[90:92, 136:138] = True  # dot
        page[marks] = (47, 70, 165)
        shadow = np.linspace(0.52, 1, page.shape[1])[None, :, None]
        np.testing.assert_array_equal(ink_mask((page * shadow).astype(np.uint8)), marks)

    def test_faint_ink_and_blank_page(self):
        page = np.full((180, 320, 3), 250, dtype=np.uint8)
        page[90, 30:195] = 180
        self.assertFalse(ink_mask(page).any())
        self.assertEqual(ink_mask(page, 24).sum(), 165)
        with TemporaryDirectory() as folder:
            source = Path(folder) / "sheet.png"
            target = Path(folder) / "mask.png"
            Image.fromarray(page).save(source)
            with self.assertRaises(ValueError):
                extract(source, target)
            self.assertFalse(target.exists())
            extract(source, target, 24)
            with Image.open(target) as mask:
                self.assertEqual(mask.size, (320, 180))
                self.assertEqual(mask.getpixel((40, 90)), 0)
            with self.assertRaises(FileExistsError):
                extract(source, source, 24)

    def test_notebook_fit_reload_and_partial_math_update(self):
        import json
        import torch
        from app.styles import MODELS, Style
        from training import fit_glyphs, fit_script

        with TemporaryDirectory() as folder:
            root = Path(folder)
            page = np.full((64, 80), 255, np.uint8)
            page[10:41, 12:15] = 0
            page[38:41, 14:31] = 0
            Image.fromarray(page).save(root / "ink.png")
            manifest = root / "labels.json"
            manifest.write_text(json.dumps([["ink.png", "г", 40, 30, [10, 32]]]))
            fit_script.train(
                manifest, MODELS["georg"], root / "fit.pt", steps=2, notebook=True
            )
            saved = Style(root / "fit.pt", "test")
            self.assertTrue(saved.flow)
            self.assertIsNone(saved.rhythm)
            self.assertEqual(saved.observed, {"г"})
            samples = [{"image": "ink.png", "box": [10, 8, 34, 45]}] * 2
            manifest.write_text(
                json.dumps(
                    {"L": {"samples": samples, "strokes": [[[0, 0], [0, 1], [1, 1]]]}}
                )
            )
            fit_glyphs.train(manifest, root / "fit.pt", root / "updated.pt")
            after = Style(root / "updated.pt", "test")
            self.assertNotEqual(after.curves["L"], saved.curves["L"])
            self.assertEqual(after.curves["∫"], saved.curves["∫"])
            self.assertEqual(saved.script, after.script)
            state = torch.load(
                root / "updated.pt", map_location="cpu", weights_only=True
            )
            state["notebook"] = torch.tensor(2)
            torch.save(state, root / "bad.pt")
            with self.assertRaises(ValueError):
                Style(root / "bad.pt", "bad")
