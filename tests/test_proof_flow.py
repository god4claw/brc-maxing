import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from app import letter_flow, motion, pen  # initialize the formula backend
from app.grid import GridFlow
from app.hand_variation import Repetitions
from app.rhythm import Hand, Rhythm, ProofRhythm
from app.style_math import GeorgFormula
from training.stroke_context import fit_bridges, fit_proof_rhythm


class ProofFlowTest(unittest.TestCase):
    def setUp(self):
        self.trace = np.linspace([-0.4, -0.23], [0, -0.17], 9)
        self.pages = [
            [
                [
                    2 * j,
                    2.45,
                    1.1 if j % 2 else 0.83,
                    0.005,
                    0.73,
                    14,
                    4 if j % 2 else 1.5,
                    4,
                ]
                for j in range(10)
            ]
            for _ in range(4)
        ]
        self.layout = Rhythm(
            (0.5, 0.04),
            (3, 0.5),
            (2, 0.4),
            (4, 0.3),
            (2.3, 0.16),
            (0, 0.01),
            (1.3, 0.22),
            (0.94, 0.15),
            (1, 0.2),
            0,
            1,
            1,
        )

    def test_grid_profile_excludes_page_breaks(self):
        t = fit_proof_rhythm(self.pages)
        a = ProofRhythm.unpack(t)
        self.assertEqual(a.pitch, (2, 0))
        self.assertAlmostEqual(a.ordinary[0], 1.1)
        self.assertAlmostEqual(a.math[0], 0.83)
        one = Hand(self.layout, 19, a)
        two = Hand(self.layout, 19, a)
        self.assertEqual(one.model.pitch, a.pitch)
        self.assertEqual(Hand(self.layout, 19).model.pitch, (2.3, 0.16))
        for _ in range(8):
            self.assertEqual(one.row(False, False, 35, 1), two.row(False, False, 35, 1))
        for bad in [t[:-1], t * float("nan"), t.long(), t * 5]:
            with self.assertRaises(ValueError):
                ProofRhythm.unpack(bad)
        with self.assertRaises(ValueError):
            fit_proof_rhythm([list(reversed(page)) for page in self.pages])

    def test_line_spacing_does_not_change_the_next_word_seed(self):
        weights = fit_proof_rhythm(self.pages)
        weights[10] = 0.4
        profile = ProofRhythm.unpack(weights)
        hand = Hand(self.layout, 31, profile)
        control = Hand(self.layout, 31, profile)
        grid = GridFlow(hand, 11)
        other = GridFlow(control, 11)
        original = GridFlow(Hand(self.layout, 31), 11)
        offsets = []
        for _ in range(20):
            self.assertEqual(grid.gap_offset, other.gap_offset)
            self.assertEqual(original.gap_offset, 0)
            offsets.append(grid.gap_offset)
            grid.begin_line()
            other.begin_line()
            original.begin_line()
        self.assertGreater(np.std(offsets), 0.17)
        grid.begin_line()
        self.assertEqual(hand.normal(), control.normal())

    def test_transitions_require_clean_evidence(self):
        forward = self.trace
        table = fit_bridges(
            [("ст", forward)] * 3 + [("то", forward), ("тт", forward[::-1])]
        )
        self.assertEqual(set(table), {"*", "ст"})
        np.testing.assert_allclose(table["ст"].numpy(), [0.2, 0.03, -0.20], atol=1e-6)
        for p in (forward[:4], forward[::-1], forward * np.nan):
            with self.assertRaises(ValueError):
                fit_bridges([("то", p)])

    def test_no_forced_junction_over_pen_lift(self):
        a, b = self.trace, self.trace + [0.49, 0.045]
        untouched = b.copy()
        goal = np.array([0.24, 0.03, -0.20])
        path, shift = motion.flow_stitch(a, b, goal)
        self.assertTrue(np.all(np.diff(path[:, 0]) > 0))
        np.testing.assert_array_equal(b, untouched)
        np.testing.assert_allclose(path[:8], a[:-1])
        np.testing.assert_allclose(path[-8:], b[1:] + shift)
        for invalid in [b[::-1], b + [1.0, 0.0], b[:4], b + [0.0, 1.0]]:
            self.assertIsNone(motion.flow_stitch(a, invalid, goal))

    def test_subword_search_excludes_entire_words(self):
        bank = {"абвгд": [[self.trace]], "а": [[self.trace]]}
        data = dict(
            keys=["*"],
            weights=torch.zeros(1, 7),
            sources={k: ["^е01"] for k in bank},
            bridges={"*": torch.tensor([0.24, 0.03, -0.20])},
        )
        model = motion.Motion(data, bank)
        for word in ("абвгд", "абвгде", "ааааа"):
            plan, _ = model.plan(bank, word, np.random.default_rng(98))
            self.assertLess(plan[0][0], len(word))
            i = 0
            while i < len(word):
                n, _ = plan[i]
                self.assertTrue(1 <= n <= 5)
                i += n
            self.assertEqual(i, len(word))
        for bad in [{}, {"*": torch.tensor([1.0, 0.0, 0.0])}]:
            with self.assertRaises(ValueError):
                motion.Motion(dict(data, bridges=bad), bank)

    def test_bound_repeat_retries_and_report_exact_copies(self):
        memory = Repetitions(seed=12)
        loop = np.c_[np.sin(np.linspace(0, 5, 50)), np.cos(np.linspace(0, 5, 50))]
        memory.choose("если", [[loop]], np.zeros(1))
        context = SimpleNamespace(
            cadence=[1], bridges={"*": True}, word_cadence=lambda *a, **kw: [1, 1, 0, 0]
        )
        style = SimpleNamespace(
            motion=context, word_model=SimpleNamespace(predict=lambda *a: (None, None))
        )
        with (
            patch.object(letter_flow, "compose", return_value=([loop], 1)),
            patch.object(letter_flow.script, "evaluate", return_value=0),
        ):
            letter_flow.render(style, "если", 15, 2, history=memory)
        self.assertEqual(
            (memory.retried, memory.repeated, memory.near, memory.copies), (3, 1, 1, 1)
        )

    def test_non_strict_inclusion_marks(self):
        self.assertEqual(len(pen.preflight(r"$A\subseteq B$ и $B\supseteq A$")), 2)
        writer = object.__new__(GeorgFormula)
        for c in ("⊆", "⊇"):
            symbol = writer._variants([c], np.random.default_rng(9))[0]
            self.assertEqual(len(symbol["strokes"]), 2)
            half, underline = symbol["strokes"]
            self.assertLess(max(v[1] for v in half), min(v[1] for v in underline))
