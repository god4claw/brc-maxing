"""Smooth within-writer changes and repetition checks local to one document."""

import numpy as np
import torch


def basis(q):
    """Quadratic and cubic displacement in the plane, shared at crossings."""
    x, y = q.T
    return np.column_stack((x * x, x * y, y * y, x * x * x, y * y * y))


def signature(paths):
    """Compare pen traces after removing location, size, slant and baseline tilt.

    Whiten the two axes and orient them by progress along the trace. Even a
    sheared or rotated copy has the same signature. No resampling for drawing.
    """
    p = np.vstack(paths).astype(float)
    p -= p.mean(0)
    vals, axes = np.linalg.eigh(p.T @ p / len(p))
    q = p @ axes / np.sqrt(np.maximum(vals, 1e-10))
    if np.linalg.det(axes) < 0:
        q[:, 1] *= -1
    direction = np.linspace(-1, 1, len(p)) @ q
    length = np.linalg.norm(direction)
    if length > 1e-7:
        x, y = direction / length
        q = q @ np.array([[x, -y], [y, x]])
    # Arc length in the normalized frame makes the comparison less
    # sensitive to the number of sample points. Pen lifts do not add length.
    d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    d[np.cumsum([len(path) for path in paths])[:-1] - 1] = 0
    s = np.r_[0, np.cumsum(d)]
    at = np.linspace(0, s[-1], 64)
    return np.stack([np.interp(at, s, t) for t in q.T], 1).astype(np.float32).ravel()


class Variations:
    def __init__(self, state):
        if (
            not isinstance(state, dict)
            or not 1 <= len(state) <= 128
            or "*" not in state
        ):
            raise ValueError("Нет статистики повторов.")
        self.effects = {}
        for c, v in state.items():
            if (
                not isinstance(c, str)
                or len(c) != 1
                or not isinstance(v, torch.Tensor)
                or v.dtype != torch.float32
                or v.ndim != 3
                or v.shape[1:] != (5, 2)
                or not 1 <= len(v) <= 4096
                or not torch.isfinite(v).all()
                or torch.linalg.vector_norm(v, dim=(1, 2)).max() > 0.121
            ):
                raise ValueError("Повреждён профиль повторов.")
            self.effects[c] = v.numpy()

    def apply(self, paths, key, rng, strength=1.0):
        """Draw from residuals of the same letter. Leave pen lifts untouched."""
        ref = self.effects.get(key[len(key) // 2], self.effects["*"])
        a, b = rng.integers(len(ref), size=2)
        # Interpolate within the observed range, including the neutral form.
        mix = rng.uniform(0, 0.32)
        coef = (ref[a] * (1 - mix) + ref[b] * mix) * rng.uniform(0.68, 1.0) * strength
        p = np.vstack(paths)
        half = np.ptp(p, axis=0).max() * 0.5
        if half < 0.12:
            return paths
        q = (p - (p.min(0) + p.max(0)) * 0.5) / half
        offset = basis(q) @ coef
        out = p + (offset - offset.mean(0)) * min(half, 1.0)
        return np.split(out, np.cumsum([len(v) for v in paths])[:-1])


class Repetitions:
    """One per document. Keep preview and final decisions identical."""

    def __init__(self, seed=None, thresholds=None):
        self.seed = seed
        self.thresholds = thresholds or {}
        self.seen = {}
        self.repeated = 0
        self.changed = 0
        self.near = 0
        self.copies = 0
        self.retried = 0

    def choose(self, word, groups, losses, *, allow_retry=False):
        original = int(np.argmin(losses))
        previous, images = self.seen.setdefault(word, ([], []))
        if not previous:
            previous.append(signature(groups[original]))
            images.append(silhouette(groups[original], len(word)))
            return original
        shapes = np.stack([signature(p) for p in groups])
        ink = np.stack([silhouette(p, len(word)) for p in groups])
        traces = np.stack(previous)
        distances = np.array(
            [np.sqrt(np.mean((traces - q) ** 2, axis=1).min()) for q in shapes]
        )
        visible = 1 - (ink @ np.stack(images).T).max(1)
        # Compare with actual repeats. Prefer a different readable option,
        # without rewarding further deviation beyond the low end of the range.
        limit = min(1.0, len(word) / 4)
        floor = self.thresholds.get(word, self.thresholds.get("*", 0.36))
        penalty = 2.5 * np.maximum(0, floor * limit - visible)
        if self.thresholds:
            # A large visual change is useful only among legible alternatives.
            penalty = np.minimum(penalty * 1.65, np.log(1.55))
        scores = losses + 1.15 * np.maximum(0, 0.41 * limit - distances) + penalty
        copy = (distances < 1.0e-4) | (visible < 1.0e-6)
        if not copy.all():
            scores[copy] = np.inf
        pick = int(np.argmin(scores))
        near = np.minimum(distances, visible) < 0.18 * limit
        if near[pick] and allow_retry:
            self.retried += 1
            return None
        if near[pick]:
            # Do not force an illegible alternative for the sake of novelty.
            # Allow at most a factor of two in relative per-letter likelihood.
            usable = (~near) & (losses <= losses[pick] + np.log(2))
            if usable.any():
                pick = int(np.argmin(np.where(usable, scores, np.inf)))
        self.repeated += 1
        self.changed += int(pick != original)
        self.near += int(near[pick])
        self.copies += int(copy[pick])
        previous.append(shapes[pick])
        images.append(ink[pick])
        return pick


def silhouette(paths, n):
    """Compare visible curves independently of drawing order and pen lifts."""
    import cv2

    pts = np.vstack(paths)
    width = min(n * 16, 160)
    size = np.array([width, 32])
    q = (size - 4) / np.maximum(0.001, np.ptp(pts, axis=0))
    origin = pts.min(0)
    mask = np.zeros((96, 3 * width), np.uint8)
    cv2.polylines(
        mask,
        [np.int32(3 * ((p - origin) * q + 2)) for p in paths],
        False,
        255,
        6,
        cv2.LINE_AA,
    )
    v = (
        cv2.resize(mask, (width, 32), interpolation=cv2.INTER_AREA)
        .astype(np.float32)
        .ravel()
    )
    return v / max(np.linalg.norm(v), 1.0)
