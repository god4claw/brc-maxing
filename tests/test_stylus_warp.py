import unittest
import numpy as np
import torch

from training.stylus_warp import (
    encode_text,
    pack_path,
    normalized,
    apply,
    deform,
    Warp,
    SIZES,
    SAMPLES,
)
from training.stylus_warp_train import augment, error
from training.stylus_warp_study import choose


def trace(n):
    t = np.linspace(0, 6, n)
    xy = np.c_[t, np.sin(t * 5)]
    p = np.c_[np.diff(xy, axis=0, prepend=[[0, 0]]), np.zeros(n)]
    p[[n // 3, -1], 2] = 1
    return p


class WarpTests(unittest.TestCase):
    def test_packing(self):
        for n in (71, 128, 301):
            q = trace(n)
            x = pack_path(q)
            self.assertEqual(x.shape, (SAMPLES, 3))
            self.assertEqual(x[:, 2].sum(), 2)
            np.testing.assert_allclose(
                np.ptp(x[:, :2], axis=0),
                np.ptp(q[:, :2].cumsum(0), axis=0),
                atol=1.0e-6,
            )
        with self.assertRaises(ValueError):
            pack_path(np.zeros((12, 3)))

    def test_letters(self):
        self.assertEqual(encode_text("dot")[:4], [4, 15, 20, 0])
        for word in ("привет", "2nd", "Came", "a", "abcdefghijkl"):
            with self.assertRaises(ValueError):
                encode_text(word)

    def test_preserve_pen_and_identity(self):
        q = trace(231)
        np.testing.assert_allclose(q, apply(q, np.zeros(8)), atol=1.0e-10)
        np.testing.assert_array_equal(q[:, 2], apply(q, np.ones(8))[:, 2])
        with self.assertRaises(ValueError):
            apply(q, [float("nan")] * 8)

    def test_order_and_no_folds(self):
        # A horizontal run with maximum width deformation must stay monotone.
        t = torch.linspace(-0.5, 0.5, 301)
        z = torch.stack([t, t * 0], dim=-1).unsqueeze(0)
        params = torch.tensor([[-1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
        self.assertTrue((deform(z, params)[0, :, 0].diff() > 0).all())
        self.assertTrue(
            (
                deform(
                    z.flip(2), torch.tensor([[0.0, 0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0]])
                )[0, :, 1].diff()
                > 0
            ).all()
        )

    def test_augmentation(self):
        x = torch.tensor(pack_path(trace(200)))[None, :, :2]
        x = normalized(x)
        torch.testing.assert_close(x, augment(x, torch.zeros(1, 8)))
        b = augment(x, torch.ones(1, 8))
        self.assertTrue(torch.isfinite(b).all())
        self.assertFalse(torch.allclose(x, b))

    def test_training(self):
        x = torch.tensor(pack_path(trace(177)))[None]
        xy = normalized(x[:, :, :2])
        aug = augment(xy, torch.ones(1, 8))
        for size in SIZES:
            net = Warp(size)
            p = net(
                aug, x[:, :, 2], torch.tensor([encode_text("ink")]), torch.zeros(1, 24)
            )
            torch.testing.assert_close(p, torch.zeros_like(p))
            loss, _ = error(normalized(deform(aug, p)), xy, (x[:, :, 2], x[:, :, 2]))
            loss.mean().backward()
            self.assertTrue(all(torch.isfinite(v.grad).all() for v in net.parameters()))

    def test_no_promotion(self):
        d = {"objective": -0.01, "relative": [0.0] * 14}
        self.assertEqual(choose({"arms": {"probe": d}}), "probe")
        d["relative"][6] = 0.02
        self.assertEqual(choose({"arms": {"probe": d}}), "g20")

    def test_paired_statistics_equal_writer_weight(self):
        from training.stylus_warp_analysis import compare
        from training.stylus_warp import ARMS

        def record(group, scale):
            scores = {
                f"{arm}_{strength}": [0, scale, scale]
                for arm in ARMS
                for strength in [40, 85]
            }
            scores.update({"g20": [0, 1, 1], "personal": [0, scale, scale]})
            return {"group": group, "scores": scores}

        result = compare([record(33, 0.5), record(33, 0.5), record(34, 1.5)])
        self.assertEqual(result["writers"], 2)
        self.assertEqual(result["comparisons"]["small_aug_85 vs g20"]["percent"], 0)

    def test_review_scope(self):
        from training.stylus_warp_review import suspected

        row = dict(group=64, word="all")
        self.assertEqual(suspected("archive", row), "absolutely")
        self.assertIsNone(suspected("test", row))
        self.assertIsNone(suspected("archive", dict(group=36, word="all")))
