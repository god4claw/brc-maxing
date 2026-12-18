import unittest
import numpy as np
from training.stylus_volume import partition
from training.stylus_angles import flatten, turns
from training.stylus_summary import paired, plateau
from training.stylus_score import profile, design, expected, unit
from training.stylus_calibration import learn


def sample(i):
    return np.full((100, 3), i, dtype="f")


class Volume(unittest.TestCase):
    def test_isolation_and_nested_diversity(self):
        pages = [{f"{i}-{j}": sample(i * 10 + j) for j in range(5)} for i in range(6)]
        pages[0]["clone"] = pages[-1]["5-0"]
        pages[0]["5-1"] = sample(201)
        pages[-1]["4-1"] = sample(201)
        del pages[-1]["5-4"]
        page, refs, targets = partition(pages)
        self.assertEqual(page, 5)
        self.assertNotIn("4-1", targets)
        self.assertTrue(set(targets).isdisjoint(w for _, w, _ in refs))
        self.assertNotIn("clone", [w for _, w, _ in refs])
        self.assertEqual(set(i for i, _, _ in refs[:5]), set(range(5)))
        self.assertEqual(len(refs), len(set(q.tobytes() for _, _, q in refs)))
        self.assertFalse(any(i == 5 for i, _, _ in refs))

    def test_one_file_is_explicit(self):
        page, refs, held = partition([{str(i): sample(i) for i in range(10)}])
        self.assertIsNone(page)
        self.assertEqual((len(refs), len(held)), (6, 4))
        with self.assertRaises(ValueError):
            partition([{str(i): sample(i) for i in range(7)}])

    def test_plateau_is_not_cherry_picked(self):
        self.assertEqual(
            plateau([(4, (0.5, 1)), (8, (1.2, 1)), (16, (1.04, 1)), (21, (1, 1))]), 16
        )
        self.assertIsNone(plateau([(4, (0.8, 0.75)), (6, (1, 1))]))
        self.assertIsNone(plateau([(4, (0.8, 1))]))

    def test_paired_bootstrap(self):
        x = [[1, 0.1, 0.2, 0.3, 0.75]] * 5
        self.assertTrue(paired(x, x)["passes"])
        self.assertFalse(paired([[1, 0.1, 0.2, 0.3, 0.5]] * 5, x)["passes"])
        self.assertFalse(paired([[1.1, 0.1, 0.2, 0.3, 1]] * 5, x)["passes"])

    def test_profile_only_reads_prefix(self):
        state = learn(np.array([design("too"), design("tilt")]), np.array([0.1, 0.3]))
        self.assertTrue(np.isfinite(expected("never", state)))
        rng = np.random.default_rng(42)
        q = rng.normal(size=(100, 3)).astype("f")
        q[:, 2] = 0
        data = dict(words=["one", "unused"], r0=q)
        self.assertTrue(np.isfinite(profile(data, 1, state)[1]))
        self.assertTrue(np.isfinite(unit(sample(0))).all())

    def test_corners_keep_lifts_and_direction_reversals(self):
        q = np.array(
            [[0, 0, 0], [1, 0.01, 0], [1, -0.01, 1], [9, 9, 0], [1, 0, 0], [-1, 0, 1]],
            dtype="f",
        )
        new = flatten(q, 0.05)
        np.testing.assert_array_equal(new[:, 2], q[:, 2])
        np.testing.assert_allclose(new[3:], q[3:])
        self.assertEqual(new[1, 1], 0)
        np.testing.assert_allclose(new[:, :2].sum(0), q[:, :2].sum(0))
        self.assertTrue(np.isfinite(turns(new)).all())
        self.assertIs(flatten(q, 0), q)


class Scaling(unittest.TestCase):
    def test_long_study_does_not_inflate_sparse_writers(self):
        from training.stylus_volume import prefixes

        self.assertEqual(prefixes(1050), [4, 8, 16, 32, 64, 128, 256, 512, 1000])
        self.assertEqual(prefixes(132), [4, 8, 16, 32, 64, 128, 132])
        self.assertEqual(prefixes(3), [])

    def test_exact_cache_requires_both_text_and_points(self):
        from training.stylus_scale import memoize, extend
        from unittest.mock import Mock

        encoder = Mock(return_value=4)
        ref = memoize(encoder)
        q = sample(1)
        ref(q, "one")
        self.assertEqual(ref(q.copy(), "one"), 4)
        ref(q, "two")
        ref(sample(2), "one")
        self.assertEqual(encoder.call_count, 3)
        self.assertEqual(extend([1, 2], 5), [1, 2, 1, 2, 1])
        self.assertEqual(extend([1, 2], 1), [1])
        with self.assertRaises(ValueError):
            extend([], 4)

    def test_brush_keeps_sentences_and_case_variants_apart(self):
        from training.stylus_long import separate
        from training.stylus_volume import key

        a, b = sorted(["one", "two"], key=key)
        rows, test = separate(
            {
                a: [
                    ("alpha", sample(1)),
                    ("beta", sample(2)),
                    ("gamma", sample(3)),
                    ("delta", sample(4)),
                    ("unused", sample(5)),
                ],
                b: [("Alpha", sample(6)), ("same", sample(1)), ("keep", sample(8))],
            }
        )
        self.assertEqual(len(test), 4)
        self.assertEqual([w for _, w, _ in rows], ["keep"])
