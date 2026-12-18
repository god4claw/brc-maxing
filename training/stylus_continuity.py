"""Tablet research. Word-conditioned stroke layout and bounded gap completion."""

from dataclasses import dataclass

import numpy as np
from training.condition_study import signature
from training.stylus_motion import context, measures, regression, reshape, guard
from training.stylus_rank import lifts
from training.stylus_rank_study import position


def layout(word):
    # Include letter location. A descending tail in the middle and at the end
    # should not get the same spatial target.
    x = context(word)
    locations = np.zeros((26, 4))
    for ch, t in zip(word, np.linspace(0, 3, len(word)), strict=True):
        locations[ord(ch) - 97] += np.maximum(0, 1 - abs(t - np.arange(4)))
    return np.r_[x, locations.ravel()]


def field(q):
    xy = q[:, :2].cumsum(0, dtype=float)
    xy = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-6)
    # Soft occupancy, measured without adding any ink across pen lifts.
    bins = np.zeros((7, 5))
    u, v = (xy * [6, 4]).T
    for a in range(2):
        for b in range(2):
            i = u.astype(int).clip(max=5) + a
            j = v.astype(int).clip(max=3) + b
            np.add.at(bins, (i, j), (1 - abs(u - i)) * (1 - abs(v - j)))
    # Short separate dots and isolated strokes are different from long spans.
    starts = np.r_[0, np.flatnonzero(q[:-1, 2] > 0.5) + 1]
    widths = np.maximum.reduceat(xy[:, 0], starts) - np.minimum.reduceat(
        xy[:, 0], starts
    )
    return np.r_[
        np.sqrt(signature(q)),
        np.sqrt(bins.ravel() / bins.sum()),
        position(q),
        widths.max(),
    ]


def gap_features(xy, i, j):
    """Features around proposed gap i..j. Caller checks the surrounding pen state."""
    a, b, c = xy[i] - xy[i - 3], xy[j] - xy[i], xy[j + 3] - xy[j]
    vectors = np.array([a, b, c])
    d = np.linalg.norm(vectors, axis=1)
    left, along, right = vectors / np.maximum(d[:, None], 1e-8)
    cos = np.array([left @ along, right @ along, left @ right])
    return np.r_[
        1.0, along, left, right, b, d[1], cos, cos**2, cos.min(), abs(b), abs(along)
    ]


def examples(q, rng):
    xy = q[:, :2].cumsum(0, dtype=float)
    xy /= max(1e-6, np.ptp(xy[:, 1]))
    spans = np.r_[0, np.flatnonzero(q[:-1, 2] > 0.5) + 1, len(q)]
    for k, (a, b) in enumerate(zip(spans[:-1], spans[1:])):
        if (
            k
            and a - spans[k - 1] >= 5
            and b - a >= 5
            and np.linalg.norm(xy[a] - xy[a - 1]) < 0.37
        ):
            yield gap_features(xy, a - 1, a), 0
        # Hide an actual continuous part of the author's stroke.
        if b - a >= 12:
            length = int(rng.integers(2, min(8, b - a - 6)))
            i = int(rng.integers(a + 3, b - length - 3))
            yield gap_features(xy, i, i + length), 1


def fit_gap(examples):
    x, y = map(np.asarray, zip(*examples))
    weights = 0.5 / np.bincount(y)[y] * len(y)
    beta = np.zeros(x.shape[1])
    eye = np.eye(len(beta)) * 4
    for _ in range(10):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -25, 25)))
        h = x.T @ ((weights * p * (1 - p))[:, None] * x) + eye
        beta += np.linalg.solve(h, x.T @ (weights * (y - p)) - eye @ beta)
    return beta


def link(q, coef, count):
    """Join only a short forward jump between substantial strokes with matching tangents."""
    if count <= 0:
        return q.copy()
    xy = q[:, :2].cumsum(0, dtype=float)
    height = np.ptp(xy[:, 1])
    if height < 1e-6:
        return q.copy()
    pos = xy / height
    spans = np.r_[0, np.flatnonzero(q[:-1, 2] > 0.5) + 1, len(q)]
    proposals = []
    for a, j, b in zip(spans[:-2], spans[1:-1], spans[2:]):
        if j - a < 6 or b - j < 6:
            continue
        i = j - 1
        jump = pos[j] - pos[i]
        length = np.linalg.norm(jump)
        if not (0.025 < length < 0.315 and jump[0] > -0.018):
            continue
        left = pos[i] - pos[i - 3]
        right = pos[j + 3] - pos[j]
        if min(np.linalg.norm(left), np.linalg.norm(right)) < 0.035:
            continue
        left /= np.linalg.norm(left)
        right /= np.linalg.norm(right)
        if min(left @ jump, right @ jump) < -0.18 * length:
            continue
        score = gap_features(pos, i, j) @ coef
        if score < 0:
            continue
        t = np.linspace(0, 1, max(3, round(length / 0.05) + 1))[:, None]
        # Cubic Hermite curve. Endpoints are locked and each tangent is
        # bounded by the gap. No edit to any existing pen-down movement.
        path = (t * t * (3 - 2 * t)) * jump + length * t * (1 - t) * (
            (1 - t) * left - t * right
        )
        steps = np.diff(path, axis=0) * height
        proposals.append((score, j, steps))
    if not proposals:
        return q.copy()
    out = []
    start = 0
    for _, j, steps in sorted(
        sorted(proposals, reverse=True)[:count], key=lambda z: z[1]
    ):
        block = q[start:j].copy()
        block[-1, 2] = 0
        arc = np.zeros((len(steps), 3), dtype=q.dtype)
        arc[:, :2] = steps
        arc[-1, 2] = q[j, 2]
        out.extend([block, arc])
        start = j + 1
    out.append(q[start:])
    return np.concatenate(out)


@dataclass
class Local:
    coef: np.ndarray
    gap: np.ndarray

    @classmethod
    def fit(cls, refs, prior):
        x, y = features(refs)
        base = prior["base"]
        w = np.ones(x.shape[1])
        w[0] = 3.0
        w[9:35] = 0.65
        return cls(
            base + regression(x * w, y - x @ base, 28) * w[:, None], prior["gap"]
        )

    def predict(self, word):
        return layout(word) @ self.coef


def features(refs):
    return np.stack([layout(w) for w, q in refs]), np.stack([field(q) for w, q in refs])


def train(groups):
    refs = sum(groups, [])
    x, y = features(refs)
    rng = np.random.default_rng(23)
    pairs = [p for _, q in refs for p in examples(q, rng)]
    return dict(
        base=regression(x, y, 12),
        gap=fit_gap(pairs),
        pairs=np.bincount([v for _, v in pairs]),
    )


def select_base(word, pools, stats, state):
    from training.stylus_minutes_study import select, prefer

    first, second = [select(stats, state, word, batch) for batch in pools]
    k = int(prefer(first, second))
    return pools[k]["lines"][[first, second][k]["pick"]]


def penalty(q, w, target, geometry, expected):
    f = field(q)
    m = measures(q, w)
    # Loss scales fixed before development. Tangent and density estimates
    # are expectations of square roots, so minimize squared distances.
    dist = (f - target) ** 2
    direction = dist[:288].sum()
    occupancy = dist[288:323].sum()
    placement = np.abs(f[323:-1] - target[323:-1]).mean()
    width = abs(m[0] - geometry[0])
    bend = np.abs(m[7:9] - geometry[7:9]).mean()
    stroke = abs(f[-1] - target[-1])
    gap = abs(lifts(q) - expected)
    movement = direction * 8 + bend * 1.1
    space = occupancy * 4 + width * 1.8 + stroke * 0.65
    breaks = 0.35 * gap + 0.45 * placement
    return np.array([movement, space, breaks])


def options(model, w, pools, stats, state, person, local, baseline=None):
    geom = person.predict(w)
    expected = stats.predict(w)[1]
    target = local.predict(w)
    if baseline is None:
        raw = select_base(w, pools, stats, state)
        base, cer, recheck, _ = guard(
            model, w, {"raw": raw, "base": reshape(raw, w, geom, 0.85)}
        )["base"]
    else:
        base, cer, recheck = baseline
    seq = [base]
    for batch in pools:
        for i, q in enumerate(batch["lines"]):
            if batch["cer"][i] > cer or batch["retime"][i] > recheck:
                continue
            trial = reshape(q, w, geom, 0.85)
            if not any(np.array_equal(trial, a) for a in seq):
                seq.append(trial)
    costs = np.stack([penalty(q, w, target, geom, expected) for q in seq])

    def pick(weights):
        cost = costs @ weights
        cost[0] -= 0.075
        return seq[cost.argmin()]

    def join(q):
        return link(q, local.gap, max(0, min(2, round(lifts(q) - expected))))

    spatial = pick([1.0, 1.0, 1.0])
    strict = pick([1.0, 1.0, 2.0])
    return dict(
        control=base,
        bridge=join(base),
        direction=pick([1.0, 0.0, 1.0]),
        spatial=spatial,
        strict=strict,
        combined=join(spatial),
        strict_join=join(strict),
    )


def assess(model, w, variants):
    from app.legibility import retime
    from scrawler.site_model import _edit_rate

    # Recheck the final paths together. Duplicate arms share a single read.
    unique = {}
    ids = {}
    for k, q in variants.items():
        name = next((x for x, v in unique.items() if np.array_equal(q, v)), k)
        ids[k] = name
        unique[name] = q
    # The recognizer stacks inputs. Curved links can change point counts.
    accepted = {}
    for length in sorted({len(q) for q in unique.values()}):
        group = {k: q for k, q in unique.items() if len(q) == length}
        batches = list(group.values())

        readings = model._read(batches + [retime(q) for q in batches])
        codes = [model.stoi[c] for c in w]
        rates = np.asarray([_edit_rate(codes, t) for t in readings]).reshape(2, -1).T
        for (k, q), (c, r) in zip(group.items(), rates, strict=True):
            accepted[k] = (q, c, r, True)
    base, c0, r0, _ = accepted["control"]
    for k, (_, c, r, _) in accepted.items():
        if c > c0 or r > r0:
            accepted[k] = (base, c0, r0, False)
    return {k: accepted[name] for k, name in ids.items()}
