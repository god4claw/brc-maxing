"""G25. Profile-conditioned stroke selection on English tablet words."""

from dataclasses import dataclass

import numpy as np

from training.stylus_continuity import layout, link, penalty
from training.stylus_motion import regression, reshape
from training.stylus_rank import lifts
from training.stylus_rank_study import position

# motion, spatial, G23 breaks, local tangent, personalized lift, incumbent margin
POLICIES = {
    "wider": (1, 1, 1, 0, 0, 0.075),
    "motion": (1, 1, 1, 1, 0, 0.14),
    "breaks": (1, 1, 1, 0, 1, 0.12),
    "joint": (1, 1, 1, 1, 1, 0.14),
    "gentle": (1, 1, 1, 0.5, 0.6, 0.33),
    "strong": (1, 1, 1, 1, 2, 0.14),
    "old_pool": (1, 1, 1, 1, 1, 0.14),
}


def trace(q):
    """Arc-weighted local tangent histograms plus separate stroke statistics."""
    xy = q[:, :2].cumsum(axis=0, dtype=float)
    xy -= xy.min(0)
    width, height = np.maximum(xy.max(0), 1e-6)
    d = np.diff(xy, axis=0)
    length = np.linalg.norm(d, axis=1)
    cuts = q[:-1, 2] > 0.5
    length[cuts] = 0
    mass = length / max(1e-6, length.sum())
    # Triangular bins interpolate between adjacent x locations and directions.
    angle = np.arctan2(d[:, 1], d[:, 0]) * (4 / np.pi)
    col = (xy[1:, 0] + xy[:-1, 0]) * (3 / width)
    phase = angle.astype(float)
    hist = np.zeros((7, 8))
    for k in (0, 1):
        for j in (0, 1):
            a = np.floor(phase).astype(int) + k
            b = np.floor(col).astype(int) + j
            np.add.at(
                hist,
                (b.clip(0, 6), a % 8),
                mass * (1 - abs(phase - a)) * (1 - abs(col - b)),
            )
    starts = np.r_[0, np.flatnonzero(cuts) + 1]
    span = np.add.reduceat(np.r_[length, 0], starts) / height
    # Short detached marks are not necessarily breaks between letters.
    small = span < 0.32
    cross = (
        (span >= 0.32)
        & (span < 0.96)
        & (
            (
                np.maximum.reduceat(xy[:, 1], starts)
                - np.minimum.reduceat(xy[:, 1], starts)
            )
            < height * 0.19
        )
    )
    body = ~(small | cross)
    return np.r_[
        np.sqrt(hist.ravel()), small.sum(), cross.sum(), body.sum(), position(q)
    ]


def matrices(refs):
    return np.stack([layout(w) for w, q in refs]), np.stack([trace(q) for w, q in refs])


def fit(groups):
    x, y = map(np.concatenate, zip(*(matrices(g) for g in groups), strict=True))
    return regression(x, y, 12)


@dataclass
class Boundary:
    coefficients: np.ndarray

    @classmethod
    def from_refs(cls, refs, prior):
        x, y = matrices(refs)
        w = np.ones(x.shape[1])
        w[0] = 3
        w[9:35] = 0.65
        return cls(prior + regression(x * w, y - x @ prior, 22) * w[:, None])

    def predict(self, word):
        return layout(word) @ self.coefficients


def mismatch(actual, target, expected):
    delta = actual - target
    # Give counts and shape separate terms. The location residual is the
    # deviation in cumulative break counts at 32 cuts, in both directions.
    local = 4.0 * (delta[:56] ** 2).sum()
    split = np.abs(delta[56:59]) @ [0.20, 0.12, 0.25]
    placed = np.abs(delta[59:]).mean()
    total = abs(actual[56:59].sum() - 1 - expected)
    return local, split + 0.60 * placed + 0.52 * total


def select(w, control, cer, retime, pools, stats, person, local, profile):
    geom = person.predict(w)
    expected = stats.predict(w)[1]
    target = local.predict(w)
    prediction = profile.predict(w)
    options = [control]
    old = 1
    for b, batch in enumerate(pools):
        for j, q in enumerate(batch["lines"]):
            if batch["cer"][j] > cer or batch["retime"][j] > retime:
                continue
            # Rank actual candidate strokes. Do not cut an existing pen-down line.
            q = reshape(q, w, geom, 0.85)
            n = max(0, min(2, round(lifts(q) - expected)))
            if n:
                q = link(q, local.gap, n)
            options.append(q)
        if b == 1:
            old = len(options)
    costs = np.array(
        [
            np.r_[
                penalty(q, w, target, geom, expected),
                mismatch(trace(q), prediction, expected),
            ]
            for q in options
        ]
    )
    if not np.isfinite(costs).all():
        raise ValueError("Nonfinite ranking cost")
    picks = {}
    for name, weights in POLICIES.items():
        scores = costs @ weights[:-1]
        scores[0] -= weights[-1]
        picks[name] = int(np.argmin(scores[:old] if name == "old_pool" else scores))
    return options, picks
