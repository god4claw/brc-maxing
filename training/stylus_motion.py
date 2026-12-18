"""G22. Conditional geometry for English tablet words. No training trajectories in state."""

from dataclasses import dataclass
import re
import string
import numpy as np
from training.stylus_rank import lifts
from training.stylus_angles import flatten

LEVELS = [0.15, 0.30, 0.50, 0.70, 0.85]
CLASSES = ["bdfhklt", "gjpqy", "ij", "aeoc", "mw", "rsuvnxz"]


def context(w):
    if not re.fullmatch("[a-z]{3,10}", w):
        raise ValueError("Expected 3–10 lowercase English letters")
    n = len(w)
    kinds = [next(i for i, s in enumerate(CLASSES) if c in s) for c in w]
    pairs = np.zeros((6, 6))
    for a, b in zip(kinds, kinds[1:]):
        pairs[a, b] += 1
    return np.r_[
        1.0,
        n / 6,
        3 / n,
        [int(i in kinds) for i in range(6)],
        [int(c in w) for c in string.ascii_lowercase],
        [w.count(c) / n for c in string.ascii_lowercase],
        np.eye(6)[kinds[0]],
        np.eye(6)[kinds[-1]],
        pairs.ravel() / n,
    ]


def equal_arc(q):
    """Common distance between observations, independently within each stroke."""
    xy = np.cumsum(q[:, :2], 0, dtype=float)
    xy -= xy.min(0)
    h = np.ptp(xy[:, 1])
    if not h > 1.0e-6 or not np.isfinite(xy).all():
        raise ValueError("Invalid tablet trace")
    segs = []
    for run in np.split(xy / h, np.flatnonzero(q[:-1, 2] > 0.5) + 1):
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run, axis=0), axis=1))]
        t = np.linspace(0, a[-1], 1 + min(2048, round(a[-1] / 0.05)))
        segs.append(np.stack([np.interp(t, a, col) for col in run.T], axis=1))
    return segs


def measures(q, w):
    segs = equal_arc(q)
    xy = np.concatenate(segs)
    d = np.diff(xy, axis=0)
    cuts = np.cumsum([len(x) for x in segs[:-1]], dtype=int) - 1
    valid = np.ones(len(d), bool)
    valid[cuts] = False
    lengths = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(lengths[:, None], 1.0e-8)
    down = valid & (unit[:, 1] > 0.62)
    slant = float(np.median(-unit[down, 0] / unit[down, 1])) if down.any() else 0.0
    # Tangent changes at a fixed arc distance. Alternating changes separate
    # small oscillations from sustained bends in a loop.
    ang = np.arctan2(unit[:, 1], unit[:, 0])
    bend = (np.diff(ang) + np.pi) % (2 * np.pi) - np.pi
    ok = valid[1:] & valid[:-1]
    absolute = abs(bend[ok])
    short = ok[:-1] & ok[1:] & (abs(bend[:-1]) < 0.6) & (abs(bend[1:]) < 0.6)
    wiggle = np.maximum(0, -bend[:-1] * bend[1:])
    turns = np.percentile(absolute, [50, 95]) if len(absolute) else np.zeros(2)
    return np.r_[
        np.log(max(np.ptp(xy[:, 0]), 0.02) / len(w)),
        slant,
        np.quantile(xy[:, 1], LEVELS),
        turns,
        np.sqrt(np.mean(wiggle[short])) if short.any() else 0.0,
        lifts(q) / len(w),
        np.mean(abs(unit[valid, 1])) if valid.any() else 0.0,
    ]


def regression(x, y, alpha):
    return np.linalg.solve(x.T @ x + alpha * np.eye(x.shape[1]), x.T @ y)


def matrices(rows):
    return np.array([context(w) for w, q in rows]), np.array(
        [measures(q, w) for w, q in rows]
    )


def train_prior(groups):
    x, y = map(np.concatenate, zip(*groups, strict=True))
    prior = regression(x, y, 6.0)
    # One robust reweighting pass limits the influence of mislabelled words.
    scale = np.maximum(np.median(abs(y - x @ prior), axis=0), 0.005)
    z = np.mean(np.minimum(abs(y - x @ prior) / scale, 6), axis=1)
    a = np.minimum(1, 1.8 / np.maximum(z, 0.001))[:, None] ** 0.5
    return dict(prior=regression(x * a, y * a, 6.0).tolist(), scale=scale.tolist())


@dataclass
class Personal:
    coef: np.ndarray
    scale: np.ndarray

    @classmethod
    def from_stats(cls, stats, prior):
        x, y = stats
        global_coef = np.asarray(prior["prior"])
        scale = np.asarray(prior["scale"])
        diff = np.clip(y - x @ global_coef, -3 * scale, 3 * scale)
        # Shared shift + stronger regularization for sparse characters and pairs.
        weights = np.r_[
            3.0,
            np.ones(8),
            np.full(26, 0.7),
            np.ones(26),
            np.full(12, 0.6),
            np.ones(36),
        ]
        adapter = regression(x * weights, diff, 20.0) * weights[:, None]
        return cls(global_coef + adapter, scale)

    def predict(self, w):
        return context(w) @ self.coef

    def choose(self, w, batch, base):
        target = self.predict(w)

        def cost(j):
            f = measures(batch["lines"][j], w)
            gap = np.minimum(abs(f - target) / self.scale, 4)
            return (
                0.55 * gap[0]
                + 0.6 * gap[1]
                + gap[2:7].mean()
                + 0.45 * gap[7:10].mean()
                + 1.1 * gap[10]
                + 0.25 * gap[11]
                + 0.28 * (j != base),
                j != base,
                j,
            )

        ids = [
            j
            for j in range(len(batch["lines"]))
            if all(batch[k][j] <= batch[k][base] for k in ("cer", "retime"))
        ]
        return min(ids, key=cost)


def reshape(q, w, target, strength):
    if not strength:
        return q.copy()
    f = measures(q, w)
    xy = np.cumsum(q[:, :2], 0, dtype=float)
    lo = xy[:, 1].min()
    height = np.ptp(xy[:, 1])
    old = np.r_[0, f[2:7], 1]
    new = np.r_[0, target[2:7], 1]
    # Piecewise monotone vertical transport. Prevent plateaux near caps and tails.
    if np.min(np.diff(old)) > 0.002:
        factor = np.diff(new) / np.diff(old)
        mass = np.diff(old) * np.clip(factor, 0.67, 1.48)
        grid = np.r_[0, mass.cumsum() / mass.sum()]
        y = (xy[:, 1] - lo) / height
        xy[:, 1] += height * strength * (np.interp(y, old, grid) - y)
    width = np.exp(np.clip(target[0] - f[0], -0.26, 0.26) * strength)
    shear = np.clip(target[1] - f[1] * width, -0.36, 0.36) * strength
    xy[:, 0] = xy[:, 0] * width - xy[:, 1] * shear
    result = q.copy()
    result[1:, :2] = np.diff(xy, axis=0)
    return result


def corners(q, w, target):
    # Compress small residuals into straight runs instead of moving corners at random.
    f = measures(q, w)
    ratio = np.clip(1.0 - target[7] / max(f[7], 0.001), 0.0, 1.0)
    h = np.ptp(q[:, 1].cumsum())
    return flatten(q, 0.018 * h * ratio)


def variants(w, batch, base, person):
    target = person.predict(w)
    chosen = person.choose(w, batch, base)
    a, b = batch["lines"][[base, chosen]]
    return dict(
        g20=a,
        rank=b,
        edge=corners(a, w, target),
        light=reshape(a, w, target, 0.45),
        full=reshape(a, w, target, 0.85),
        flow=corners(reshape(a, w, target, 0.85), w, target),
        combined=corners(reshape(b, w, target, 0.85), w, target),
    )


def guard(model, w, options):
    from app.legibility import retime
    from scrawler.site_model import _edit_rate

    target = [model.stoi[c] for c in w]
    seq = list(options.values())
    readings = model._read(seq + [retime(q) for q in seq])
    rates = np.array([_edit_rate(target, t) for t in readings]).reshape(2, -1).T
    return {
        k: (options[k], c, r, True)
        if c <= rates[0, 0] and r <= rates[0, 1]
        else (seq[0], *rates[0], False)
        for k, (c, r) in zip(options, rates, strict=True)
    }
