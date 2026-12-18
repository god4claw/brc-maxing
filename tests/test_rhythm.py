from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from app import pen, styles
from app.grid import GridFlow, continues
from app.rhythm import Hand, Rhythm, fit_sheet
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

    def test_grid_breaks_are_structural(self):
        line = "Рассмотрим произвольную перестановку"
        self.assertTrue(continues(line, "и выберем элемент"))
        for following in (
            "",
            "---",
            "  и оставим отступ",
            "Задача №2",
            "№3",
            "$f(x)=1$",
            "1) следующее утверждение",
            "Ответ",
        ):
            self.assertFalse(continues(line, following))
        self.assertFalse(continues("  " + line, line))
        self.assertFalse(continues("$" + "x+" * 20 + "1$", line))

    def test_grid_preserves_rows_of_constraints(self):
        line = "При обратном порядке область разбиваем при $x=2$"
        self.assertFalse(continues(line, r"$0\le x\le 2$, $0\le y\le x^2$"))
        self.assertTrue(continues(line, "$x$ и $y$ выбираем из области"))
        self.assertFalse(
            continues(
                "Поменяем порядок интегрирования.", "Если точка лежит в области, то"
            )
        )

    def test_grid_moves_whole_words_and_keeps_formula_geometry(self):
        flow = GridFlow(Hand(self.style.rhythm, 24), 24)
        points = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, 0.0]])
        shifts, gaps = [], []
        for i in range(25):
            math = i % 2 == 0
            flow.push(
                [points],
                points,
                math,
                "x" if math else "два",
                1,
                "$x$" if math else "два",
                0.5,
            )
            item = flow.pending[-1]
            (path,) = item.paths
            np.testing.assert_array_equal(path[:, 0], points[:, 0])
            if math:
                np.testing.assert_allclose(path - path[0], points)
            else:
                shifts.append(path[-1, 1] - path[0, 1])
                gaps.append(item.gap)
        self.assertGreater(np.ptp(shifts), 0.04)
        self.assertGreater(np.std(gaps), 0.35)

    def test_grid_reflow_preserves_source_text_and_preview(self):
        lines = [
            "Проверим корректность определения.",
            "Пусть дана группа порядка двадцать.",
            "Значит, рассмотрим сначала подгруппу.",
            "",
            "  Проверим ответ",
            "---",
            "Следовательно",
        ]
        text = "\n".join(lines)
        previews = []
        pages, warnings, meta = pen.generate(
            text,
            self.style,
            lambda _: None,
            923,
            6,
            paper="grid",
            on_page=lambda ps: previews.append(deepcopy(ps)),
        )
        self.assertFalse(warnings)
        self.assertEqual(previews, [pages[:1], pages])
        spans = meta["proof_rows"]
        self.assertEqual([s["lines"] for s in spans[-2:]], [[5], [7]])
        self.assertEqual(
            " ".join(s["text"] for s in spans),
            " ".join(line.strip() for line in lines if line and line != "---"),
        )
        self.assertTrue(any(len(s["lines"]) > 1 for s in spans))
        for j, page in enumerate(pages, 1):
            bottom = 0
            for span in spans:
                if span["page"] != j:
                    continue
                pts = np.concatenate(page[span["start"] : span["end"]])
                self.assertTrue((pts > [0, bottom]).all())
                self.assertTrue((pts < [827, 1070]).all())
                bottom = pts[:, 1].max()

    def test_grid_compression_preserves_gap_and_suppresses_layout_data(self):
        page = [
            [[20, 1050], [50, 1051]],
            [[80, 1053], [155, 1100]],
        ]
        rows = [dict(start=0, end=2, spaces=[(1, 30)])]
        scale = fit_sheet(page, rows, grid=True)
        self.assertLess(scale, 1)
        self.assertAlmostEqual(page[1][0][0] - page[0][-1][0], 30, places=2)
        self.assertLessEqual(page[1][-1][1], 1056)
        self.assertNotIn("spaces", rows[0])

    def test_grid_proof_keeps_tex_and_glued_suffix(self):
        flow = GridFlow(Hand(self.style.rhythm, 15), 15)
        source = "$i$-я кнопка, $x$ — ответ."
        tail = source
        for math, word in pen.tokens(source, True):
            pts = np.array([[0.0, 0.0], [8.0, 1.0]])
            tail = flow.push([pts], pts, math, word, 7, tail, 0)
            if word == "-я":
                self.assertFalse(flow.ready(3))
        self.assertFalse(tail)
        _, proof = flow.take()
        self.assertEqual(proof["text"], source)
        self.assertEqual(proof["lines"], [7])
