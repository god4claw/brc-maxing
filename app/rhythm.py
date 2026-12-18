"""Page and word rhythm for notebook adapters. Distances are in grid cells."""

from dataclasses import dataclass, replace

import numpy as np

from .lettering import GRID


@dataclass(frozen=True)
class Rhythm:
    # Each pair is the median and robust standard deviation.
    height: tuple
    margin: tuple
    number: tuple
    equation: tuple
    pitch: tuple
    drift: tuple
    ordinary: tuple
    short: tuple
    math: tuple
    # Regularized within-sheet change at math boundaries.
    math_shift: float
    short_width: float
    long_width: float

    @classmethod
    def unpack(cls, tensor):
        if tensor is None:
            return None
        if not hasattr(tensor, "is_floating_point") or not tensor.is_floating_point():
            raise ValueError("Повреждены параметры страницы.")
        a = tensor.detach().cpu().float().numpy()
        bounds = np.array(
            [
                [0.45, 1, 0.2],
                [1, 8, 3],
                [0.5, 8, 3],
                [1, 12, 5],
                [1.5, 4, 1],
                [-0.04, 0.04, 0.05],
                *([[0.5, 3, 1.5]] * 3),
            ]
        )
        if (
            a.shape != (21,)
            or not np.isfinite(a).all()
            or abs(a[-3]) > 0.6
            or np.max(np.abs(a[-2:] - 1)) > 0.2
        ):
            raise ValueError("Повреждены параметры страницы.")
        m, s = a[:-3].reshape(-1, 2).T
        if not (
            (bounds[:, 0] <= m) & (m <= bounds[:, 1]) & (s >= 0) & (s <= bounds[:, 2])
        ).all():
            raise ValueError("Недопустимый масштаб страницы.")
        return cls(*zip(m.tolist(), s.tolist()), *a[-3:].tolist())


@dataclass(frozen=True)
class ProofRhythm:
    """Optional row correlations and measured distances on squared paper."""

    correlations: tuple
    pitch: tuple
    margin: tuple
    equation: tuple
    ordinary: tuple
    math: tuple

    @classmethod
    def unpack(cls, tensor):
        if tensor is None:
            return None
        if (
            not hasattr(tensor, "is_floating_point")
            or not tensor.is_floating_point()
            or tensor.shape != (13,)
        ):
            raise ValueError("Повреждён профиль строк.")
        a = tensor.detach().cpu().float().numpy()
        pairs = a[3:].reshape(-1, 2)
        lo = np.array([1.5, 1, 1, 0.5, 0.5])
        hi = np.array([3.1, 8, 12, 3, 3])
        if not (
            np.isfinite(a).all()
            and (abs(a[:3]) <= 0.85).all()
            and (lo <= pairs[:, 0]).all()
            and (pairs[:, 0] <= hi).all()
            and (pairs[:, 1] >= 0).all()
            and (pairs[:, 1] <= [1, 3, 5, 1.5, 1.5]).all()
        ):
            raise ValueError("Недопустимый ритм строк.")
        return cls(tuple(a[:3].tolist()), *map(tuple, pairs.tolist()))

    def apply(self, model):
        return replace(
            model,
            # Restore part of the measured lowercase height lost on long
            # lines when grid fitting contracts all the pen movements.
            height=(min(1.0, model.height[0] * 1.065), model.height[1]),
            pitch=self.pitch,
            margin=self.margin,
            equation=self.equation,
            ordinary=self.ordinary,
            math=self.math,
        )


class Hand:
    """Keep neighbouring rows related without coupling the pen seed to pagination."""

    def __init__(self, model, seed, proof=None):
        self.proof = proof
        self.model = proof.apply(model) if proof else model
        self.rng = np.random.default_rng([seed, 501])
        self.new_page()

    def new_page(self):
        self.left = self.normal() * (0.24 if self.proof else 0.72)
        self.size = self.normal() * (0.26 if self.proof else 0.38)
        self.offset = self.slope = self.scale = 0.0
        self.top = GRID * (2.65 + 0.26 * self.normal())

    def normal(self):
        return float(np.clip(self.rng.normal(), -1.75, 1.75))

    def gap(self, previous, current, position):
        math, word = current
        prev_math, prev = previous
        r = self.model
        centre, spread = r.ordinary
        if math or prev_math:
            centre, spread = r.math
            centre += r.math_shift * (np.clip(position, 0, 1) - 0.5)
        elif min(len(w.strip(".,:;!?")) for w in (prev, word)) <= 3:
            centre, spread = r.short
        return float(np.clip(centre + spread * self.normal(), 0.78, 2.85) / r.height[0])

    def row(self, number, indent, width, factor):
        r = self.model
        offset, scale, slope = (
            self.proof.correlations if self.proof else (0.51, 0.52, 0.35)
        )
        # For an AR(1) process the innovation variance is 1-rho² times
        # its stationary variance. Page offsets must not dominate row changes.
        dx, dz, dy = (0.56, 0.48, 0.6)
        if self.proof:
            dx, dz, dy = (1 - np.square(self.proof.correlations)) ** 0.5
        self.offset = offset * self.offset + dx * self.normal()
        self.scale = scale * self.scale + dz * self.normal()
        self.slope = slope * self.slope + dy * self.normal()
        m, s = r.number if number else r.equation if indent else r.margin
        left = GRID * np.clip(m + min(s, 1.55) * (self.left + self.offset), 1.65, 9.0)
        height = GRID * factor * (r.height[0] + r.height[1] * (self.size + self.scale))
        # Give long rows back part of the indent before reducing letter size.
        left -= min(0.58 * GRID, max(0.0, left + width * height - 798) * 0.28)
        height = min(height, (798 - left) / max(1, width))
        pitch = GRID * factor * (r.pitch[0] + min(0.34, r.pitch[1]) * self.normal())
        slope = np.clip(r.drift[0] + self.slope * r.drift[1], -0.018, 0.018)
        return left, height, pitch, slope

    def word(self, paths, math, token):
        letters = token.strip(".,:;!?")
        if math or not letters.isalpha():
            return paths
        # One smooth local compression of the lower case band. Joined ends
        # and loops move together. Never modify the number of pen lifts.
        width = self.model.short_width if len(letters) < 6 else self.model.long_width
        height = 1 + 0.044 * self.normal()
        strength = (
            self.rng.uniform(0.06, 0.145)
            if len(token) >= 4 and self.rng.random() < 0.32
            else 0
        )
        centre = self.rng.uniform(0.15, 0.85) * max(p[:, 0].max() for p in paths)
        # Do not mutate source arrays.
        result = []
        for path in paths:
            p = path.copy()
            x, y = p.T
            y *= height - strength * np.exp(-0.5 * ((x - centre) / 0.86) ** 2)
            x *= width
            result.append(p)
        return result


def fit_sheet(page, spans, *, grid=False):
    """Fit a packed sheet before its preview is published. Preserve row anchors
    and aspect ratios. Only take surplus white space between ink envelopes."""
    gaps = [s.pop("spaces", ()) for s in spans]
    groups = [page[s["start"] : s["end"]] for s in spans]
    bottom = max(max(p[1] for p in path) for path in groups[-1])
    if bottom <= 1056:
        return 1.0
    points = [np.concatenate(row) for row in groups]
    starts = np.array([a.min(0) for a in points])
    ends = np.array([a[:, 1].max() for a in points])
    spare = np.maximum(0.0, starts[1:, 1] - ends[:-1] - 6.0)
    remove = min((bottom - 1056) / max(spare.sum(), 0.001), 0.80 if grid else 0.55)
    shifts = np.r_[0.0, np.cumsum(spare) * remove]
    scale = 1056 / (bottom - shifts[-1])
    for span, row, (left, _), shift, spaces in zip(spans, groups, starts, shifts, gaps):
        offset = np.array([left * (1 - scale), -shift * scale])
        # On squared paper retain the measured space between words even
        # when the glyphs have to shrink. Never stretch a word or formula.
        restore = dict(spaces)
        for i, path in enumerate(row):
            offset[0] += restore.get(i, 0) * (1 - scale)
            page[span["start"] + i] = (
                (np.asarray(path) * scale + offset).round(2).tolist()
            )
    return scale
