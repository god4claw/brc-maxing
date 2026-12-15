from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from app import pen, styles
from app.rhythm import Hand, Rhythm
from training.fit_rhythm import fit, width_factors
from training.check_rhythm import spaces


class NotebookRhythm(TestCase):
    def setUp(self):
        self.style = styles.load("georg")

    def test_spacing_estimator_preserves_reading_order(self):
        row = [[(x, 0), (x + 5, 1)] for x in [65, 0, 40, 59, 35]]
        np.testing.assert_allclose(spaces(row, 2), np.array([30, 14]) / 19.15)
        with self.assertRaises(ValueError):
            spaces(row, 5)

    def test_xi_has_continuous_pen_path(self):
        strokes = self.style.curves["ξ"]
        self.assertEqual(len(strokes), 1)
        self.assertGreater(np.ptp(np.array(strokes[0])[:, 1]), 0.9)

    def test_validated_optional_parameters(self):
        self.assertIsNone(Rhythm.unpack(None))
        raw = torch.load(styles.MODELS["georg"], map_location="cpu", weights_only=True)[
            "rhythm"
        ]
        self.assertEqual(Rhythm.unpack(raw), self.style.rhythm)
        for t in (raw[:-1], raw * float("inf"), raw.long(), raw * 0, raw + 0.5):
            with self.assertRaises(ValueError):
                Rhythm.unpack(t)

    def test_fit_requires_consistent_within_sheet_signal(self):
        sheet = dict(
            heights=[0.72],
            drift=[0.0],
            gaps=[["p", 0.3, 1.7], ["s", 0.6, 1.45], ["m", 0.3, 1.4], ["m", 0.8, 1.9]],
            rows=[
                ["number", 0.1, 2.8, 3],
                ["text", 0.2, 4.2, 5.5],
                ["eq", 0.3, 5.6, 8],
            ],
        )
        sheets = [deepcopy(sheet) for _ in range(6)]
        self.assertGreater(Rhythm.unpack(fit(sheets)).math_shift, 0)
        for s in sheets[:3]:
            s["gaps"][-1][2] = 0.9
        self.assertEqual(Rhythm.unpack(fit(sheets)).math_shift, 0)
        self.assertEqual(width_factors(self.style, []), [1.0, 1.0])
        with self.assertRaises(ValueError):
            fit([sheet])

    def test_context_and_page_position(self):
        hand = Hand(self.style.rhythm, 124)
        a, b, c = (False, "любой"), (False, "для"), (True, "x")
        with patch.object(hand, "normal", return_value=0):
            self.assertLess(hand.gap(b, a, 0), hand.gap(a, a, 0))
            self.assertEqual(hand.gap(a, a, 0), hand.gap(a, a, 1))
            self.assertLess(hand.gap(c, a, 0), hand.gap(c, a, 1))
            num, text, eq = [
                hand.row(n, e, 18, 1)[0]
                for n, e in [(True, False), (False, False), (False, True)]
            ]
            self.assertLess(num, text)
            self.assertLess(text, eq)

    def test_no_extra_pen_lifts_or_formula_warp(self):
        hand = Hand(self.style.rhythm, 12)
        loop = np.array([[0.0, 0.0], [0.5, -1.0], [1.0, 0.0], [0.0, 0.0]])
        before = loop.copy()
        for _ in range(20):
            paths = hand.word([loop], False, "петля")
            self.assertEqual(len(paths), 1)
            np.testing.assert_array_equal(paths[0][0], paths[0][-1])
            self.assertTrue(0.7 < -paths[0][1, 1] < 1.15)
            np.testing.assert_array_equal(hand.word([loop], True, "abc")[0], before)
        np.testing.assert_array_equal(loop, before)

    def test_dense_and_automatic_breaks_freeze_preview(self):
        text = "\n".join(["Порядок группы"] * 27 + ["---"] + ["Следовательно"] * 36)
        snapshots = []
        pages, warnings, meta = pen.generate(
            text,
            self.style,
            lambda _: None,
            923,
            6,
            on_page=lambda ps: snapshots.append(deepcopy(ps)),
        )
        self.assertFalse(warnings)
        self.assertEqual(len(pages), 3)
        self.assertEqual(snapshots, [pages[:1], pages[:2]])
        self.assertEqual(len(meta["proof_rows"]), 63)
        for j, page in enumerate(pages, 1):
            bottom = 0
            for row in meta["proof_rows"]:
                if row["page"] != j:
                    continue
                pts = np.concatenate(page[row["start"] : row["end"]])
                self.assertTrue((pts > [0, bottom]).all())
                self.assertTrue((pts < [827, 1070]).all())
                bottom = pts[:, 1].max()
