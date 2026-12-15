from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from app import formulas, pen, script, styles


class Script(TestCase):
    def setUp(self):
        self.style = styles.load("georg")

    def test_complete_alphabet_and_learned_subset(self):
        alphabet = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
        self.assertEqual(
            set(self.style.script), set(alphabet + alphabet.upper() + "0123456789")
        )
        self.assertEqual(len(self.style.observed), 44)
        for c, paths in self.style.script.items():
            modes = self.style.variation[c]
            self.assertEqual(list(map(len, paths)), list(map(len, modes)))
            if np.any(np.concatenate(modes)):
                self.assertIn(c, self.style.observed)
            for seed in range(10):
                out = script.glyph(paths, np.random.default_rng(seed), 0, 1, 0, modes)
                self.assertEqual(len(out), len(paths))
                for path in out:
                    self.assertTrue(np.isfinite(path).all())
                    self.assertLessEqual(
                        np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 0.130001
                    )

    def test_script_is_deterministic_but_words_vary(self):
        with patch.object(pen.ink, "pen_model", side_effect=AssertionError):
            text = "положим\nположим\n---\nРешение в 2026 году."

            def run():
                return pen.generate(text, self.style, lambda _: None, 923, 6)

            a, warnings, meta = run()
            self.assertEqual(a, run()[0])
            self.assertFalse(warnings)
            self.assertEqual(meta["scripted"], meta["segments"])
            self.assertEqual(len(a), 2)
            bounds = []
            for row in meta["proof_rows"][:2]:
                bounds.append(
                    np.ptp(np.concatenate(a[0][row["start"] : row["end"]]), axis=0)
                )
            self.assertFalse(np.allclose(*bounds))

    def test_accents_and_lifts(self):
        for text, expected in [
            ("ё", 3),
            ("й", 2),
            ("е е", 2),
            ("а. а", 3),
            ("и: и", 4),
        ]:
            _, out, _ = script.render(
                self.style.script, text, 2.0, 123, 2, self.style.variation
            )
            self.assertEqual(len(out), expected)
        self.assertIsNone(script.render(self.style.script, "ABC", 2.0, 123, 2))

    def test_unsupported_token_does_not_replace_surrounding_handwriting(self):
        writer = pen.Writer(self.style, 923)
        with patch.object(
            writer, "_trial", side_effect=ValueError("fallback")
        ) as trial:
            with self.assertRaisesRegex(ValueError, "fallback"):
                writer.part(False, "Положим alpha тогда")
        self.assertEqual(trial.call_args.args[0], "alpha")
        self.assertTrue(writer.metrics[0]["script"])

    def test_legacy_and_invalid_weights(self):
        weights = torch.load(
            styles.MODELS["georg"], map_location="cpu", weights_only=True
        )
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "style.pt"
            for bad in (
                torch.zeros(2, 2),
                torch.full_like(weights["variation"], float("nan")),
            ):
                torch.save(dict(weights, variation=bad), p)
                with self.assertRaises(ValueError):
                    styles.Style(p, "test")
            for key in ["variation", "script", "observed"]:
                weights.pop(key)
            torch.save(weights, p)
            self.assertFalse(styles.Style(p, "legacy").script)

    def test_trigonometric_spacing(self):
        self.assertEqual(formulas.canonical(r"\cos^2 y"), r"\operatorname{c\,o\,s}^2 y")
        self.assertEqual(
            formulas.canonical(r"\arctg x"), r"\operatorname{a\,r\,c\,t\,g} x"
        )
        self.assertEqual(formulas.canonical(r"\cosh y"), r"\cosh y")

    def test_notebook_connections_respect_word_boundaries(self):
        self.assertTrue(self.style.flow)
        self.assertTrue(set("гзйкхьэюёТ") <= self.style.observed)
        for word in ("е е", "а,и", "о о", "п.р", "е-и"):
            for seed in range(10):
                _, _, joins = script.render(
                    self.style.script, word, 2, seed, 3, self.style.variation, flow=True
                )
                self.assertEqual(joins, 0)
        for seed in range(10):
            score, paths, _ = script.render(
                self.style.script,
                "подгруппу рассмотрим",
                2,
                seed,
                6,
                self.style.variation,
                flow=True,
            )
            self.assertLess(score, 1)
            for path in paths:
                self.assertLessEqual(
                    np.linalg.norm(np.diff(path, axis=0), axis=1).max(), 0.130001
                )
