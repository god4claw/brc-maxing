import unittest

import numpy as np
import torch

from app import pen, styles
from app.hand_variation import Repetitions, Variations, signature, silhouette
from app.ink_reader import InkReader, components, reader_net
from training.stroke_context import fit_continuity, fit_variation


class TestVariations(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0, 2 * np.pi, 40)
        self.loop = np.c_[np.cos(t), np.sin(t)]
        self.open = np.c_[np.cos(t), np.sin(t * 0.51) + 0.4 * t]

    def test_signature_removes_affine_changes(self):
        altered = self.loop @ np.array([[1.1, 0.15], [-0.12, 0.8]]) + [4, 3]
        np.testing.assert_allclose(
            signature([self.loop]), signature([altered]), atol=1.0e-5
        )
        self.assertGreater(
            np.linalg.norm(signature([self.loop]) - signature([self.open])), 0.2
        )
        # Compare ink too, irrespective of how a path was split.
        a = silhouette([self.loop], 4)
        b = silhouette([self.loop[:18], self.loop[17:]], 4)
        self.assertGreater(a @ b, 0.999)

    def test_reselection_is_document_local(self):
        memory = Repetitions()
        self.assertEqual(memory.choose("если", [[self.loop]], np.zeros(1)), 0)
        self.assertIsNone(
            memory.choose("если", [[self.loop]], np.zeros(1), allow_retry=True)
        )
        self.assertEqual(memory.repeated, 0)
        copy = self.loop @ np.array([[0.9, 0.05], [-0.1, 1.0]])
        options = [[copy], [self.open]]
        self.assertEqual(memory.choose("если", options, np.array([0.0, 0.1])), 1)
        self.assertEqual((memory.repeated, memory.changed, memory.retried), (1, 1, 1))
        self.assertEqual(Repetitions().choose("если", options, np.array([0.0, 0.1])), 0)

    def test_consistent_joins_and_weights(self):
        lower = [self.loop]
        double = [self.loop, self.loop + [3, 0]]
        self.assertEqual(components(lower), 1)
        self.assertEqual(components(double), 2)
        rows = (
            [("если", lower, 0.16)] * 3
            + [("тогда", lower, 0.16)] * 3
            + [("тогда", double, 0.16)]
        )
        c = fit_continuity(rows)
        self.assertEqual(c["single"], ["если"])
        reader = InkReader(
            dict(alphabet="если", weights=reader_net(4).state_dict(), continuity=c)
        )
        self.assertTrue(np.isfinite(reader.losses("если", [lower, double])).all())
        with self.assertRaises(ValueError):
            InkReader(
                dict(
                    alphabet="если",
                    weights={},
                    continuity={"costs": {"е": float("nan")}, "single": []},
                )
            )

    def test_smooth_changes_preserve_shared_points(self):
        views = []
        for shift in (-0.08, 0.0, 0.09):
            points = self.loop.copy()
            points[:, 0] += shift * points[:, 1] ** 2
            views.append(("о", [[points]]))
        v = Variations(fit_variation(views))
        paths = [self.loop[:18], self.loop[17:]]
        small = v.apply(paths, "о", np.random.default_rng(42))
        np.testing.assert_array_equal(small[0][-1], small[1][0])
        self.assertFalse(np.allclose(small[0], paths[0]))
        self.assertLess(np.max(np.abs(small[0] - paths[0])), 0.14)
        with self.assertRaises(ValueError):
            Variations({"*": torch.ones((1, 5, 2))})

    @unittest.skipUnless(styles.MOTION_PROFILE.is_file(), "private weights")
    def test_same_document_reproducible_across_writers(self):
        st = styles.load("matvey-motion")
        if not st.variation_fields:
            self.skipTest("older private profile")
        writers = [pen.Writer(st, 319, 6), pen.Writer(st, 319, 6)]
        seen = []
        for word in ("если", "и", "если,", "если", "и", "если"):
            a, b = [w.prose(word)[0] for w in writers]
            np.testing.assert_array_equal(np.vstack(a), np.vstack(b))
            if word == "если":
                q = signature(a)
                for previous in seen:
                    self.assertGreater(np.linalg.norm(q - previous), 1.0e-3)
                seen.append(q)
        self.assertEqual(writers[0].history.repeated, 4)
        self.assertIsNot(writers[0].history, writers[1].history)
