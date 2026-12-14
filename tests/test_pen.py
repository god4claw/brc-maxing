from unittest import TestCase
from unittest.mock import patch
import numpy as np
import torch

from app import main, pen, transfer, joins


class PenTests(TestCase):
    def test_temporary_style(self):
        q = np.random.default_rng(42).normal(0, 0.05, (530, 3)).astype(np.float32)
        q[:, 2] = 0
        q[::16, 2] = 1
        other = q.copy()
        other[:, 0] += 0.7 * other[:, 1]
        a = transfer.Profile([(q, "ранняя строка"), (q, "новая запись")])
        b = transfer.Profile([(other, "другой автор")])
        first = a.transfer(q, transfer.features(q))
        second = b.transfer(q, transfer.features(q))
        self.assertEqual(a.anchor("запись"), 1)
        np.testing.assert_array_equal(a.transfer(q, transfer.features(q)), first)
        np.testing.assert_array_equal(second[:, 2], q[:, 2])
        self.assertFalse(np.allclose(first, second))
        self.assertLess(
            b.distance(transfer.features(second)), b.distance(transfer.features(q))
        )

    def test_joins_reconstruct_missing_path(self):
        q = np.zeros((100, 3), dtype=np.float32)
        q[:, 0] = 0.04
        q[:, 1] = 0.02 * np.sin(np.arange(100) * 0.3)
        labels = np.full(100, 2)
        style = np.array([0.2, 0.1, 0.3, 0.2, 0.3])
        centre = np.array([50])
        x, ids, _, _ = joins.windows(q, labels, style, centre)
        # A perturbation confined to the masked region leaves both endpoints fixed.
        q[49, 1] += 0.15
        q[50, 1] -= 0.15
        y, _, _, _ = joins.windows(q, labels, style, centre)
        np.testing.assert_allclose(x, y, atol=1e-5)
        model = joins.network()
        with torch.no_grad():
            path, lift = model(torch.from_numpy(x), torch.from_numpy(ids))
        self.assertEqual(tuple(path.shape), (1, 7, 2))
        self.assertTrue(torch.isfinite(path).all() and torch.isfinite(lift).all())

    def test_new_writer_uses_only_the_photo(self):
        key = "test-photo"
        ref = [(np.zeros((20, 3)), "строка")]
        with (
            patch.object(main.archive, "list_pages", side_effect=AssertionError),
            patch.object(pen, "fragment", return_value=ref),
            patch.object(pen, "generate", return_value=([[]], [], {})) as generate,
            patch.object(main, "save_work") as save,
        ):
            try:
                main.run(
                    key,
                    "Текст",
                    "solution",
                    True,
                    None,
                    False,
                    True,
                    stroke=True,
                    fragment=b"photo",
                )
                self.assertEqual(main.jobs[key]["status"], "done")
                self.assertEqual(generate.call_args.args[1], ref)
                report = save.call_args.args[-1]
                self.assertTrue(report["fragment"])
                self.assertEqual(report["sources"], [])
                self.assertFalse(report["context"])
            finally:
                main.jobs.pop(key, None)

    def test_composition(self):
        with patch.object(pen, "Writer") as cls:
            cls.return_value.spacing = None
            writer = cls.return_value
            writer.refs = []
            writer.metrics = []
            writer.rng = np.random.default_rng(42)
            writer.part.return_value = (
                [np.array([[0.0, 0.0], [48.0, -1.0], [65.0, 1.0]])],
                False,
            )
            pages, w, _ = pen.generate("Тогда $x$\n---\nОтвет", [], lambda _: None, 42)
            self.assertEqual([len(p) for p in pages], [2, 1])
            self.assertEqual(w, [])
            for page in pages:
                for points in page:
                    self.assertTrue((np.array(points) > 0).all())
                    self.assertTrue((np.array(points) < [827, 1070]).all())
            writer.part.return_value = ([np.array([[0.0, 0.0], [170.0, 1.0]])], False)
            with self.assertRaises(ValueError):
                pen.generate("$x$", [], lambda _: None, 42)

    def test_slope_and_input(self):
        self.assertIsNone(pen.slant(np.ones((5, 2))))
        d = np.linspace(-0.2, 0.2, 200)
        self.assertAlmostEqual(pen.slant(np.column_stack([-0.31 * d, d])), 0.31)
        self.assertEqual(
            list(pen.chunks("Тогда $x+1$")), [(False, "Тогда"), (True, "x+1")]
        )
        pen.safe("а" * 12000)
        for bad in ["", "$x", r"$\href{a}$", "x" * 12001]:
            with self.assertRaises(ValueError):
                pen.safe(bad)
        with self.assertRaises(ValueError):
            pen.select([])
