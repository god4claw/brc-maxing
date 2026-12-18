"""One-stroke exercise headings measured together with their neighbouring lines."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Heading:
    sign: np.ndarray
    gap: float
    center: float
    first_left: float
    after: float
    before: float

    def attach(self, digits, alignment=None):
        """Relative geometry uses the actual height of this particular number."""
        pts = np.concatenate(digits)
        height = np.ptp(pts[:, 1])
        sign = self.sign * height + [0.0, pts[:, 1].max()]
        gap = self.gap * height
        if alignment is not None and height > 0:
            # Use the visible separation, including any overhang of the
            # first digit. Keep both the trace and the source digits intact.
            dx, dy, typical = alignment * height
            sign[:, 1] += dy
            edge = sign[:, 0].max()
            nearby = pts[pts[:, 0] <= pts[:, 0].min() + height].copy()
            nearby[:, 0] += edge + gap - pts[:, 0].min()
            distance = np.linalg.norm(sign[:, None] - nearby, axis=2).min()
            shift = dx + 0.12 * (typical - distance)
            gap = max(
                0.16 * height, gap + np.clip(shift, -0.12 * height, 0.12 * height)
            )
        spacing = self.sign[:, 0].max() * height + gap
        shift = spacing - pts[:, 0].min()
        return [sign, *(p + [shift, 0] for p in digits)]


class Numero:
    def __init__(self, examples):
        self.examples = examples
        self.last = None

    @staticmethod
    def unpack(tensor):
        if tensor is None:
            return None
        if (
            not hasattr(tensor, "is_floating_point")
            or not tensor.is_floating_point()
            or tensor.ndim != 2
            or tensor.shape[1] != 88
            or not 2 <= len(tensor) <= 64
        ):
            raise ValueError("Повреждён профиль номера задачи.")
        rows = tensor.detach().cpu().double().numpy()
        # Ratios to digit height, then distances in grid cells and 40 arc samples.
        lo = [0.3, 0.3, 0.1, -0.5, 14, 1, 0.2, 0.3]
        hi = [1.6, 1.5, 0.9, 0.5, 28, 8, 2, 2]
        points = rows[:, 8:].reshape(len(rows), 40, 2)
        if not (
            np.isfinite(rows).all()
            and (lo <= rows[:, :8]).all()
            and (rows[:, :8] <= hi).all()
            and (points >= 0).all()
            and (points <= 1).all()
            and (np.ptp(points, axis=1) > 0.9).all()
            and (points[:, -1, 0] - points[:, 0, 0] > 0.55).all()
        ):
            raise ValueError("Недопустимая геометрия номера задачи.")
        return rows

    @staticmethod
    def unpack_alignment(tensor):
        if tensor is None:
            return None
        if (
            not hasattr(tensor, "is_floating_point")
            or not tensor.is_floating_point()
            or tensor.shape != (3, 3)
        ):
            raise ValueError("Повреждены интервалы номера задачи.")
        rows = tensor.detach().cpu().double().numpy()
        if not (
            np.isfinite(rows).all()
            and (abs(rows[:, :2]) <= 0.2).all()
            and (rows[:, 2] >= 0.1).all()
            and (rows[:, 2] <= 0.9).all()
        ):
            raise ValueError("Недопустимые интервалы номера задачи.")
        return rows

    def draw(self, rng):
        # Exclude the last primary sample and interpolate only nearby movements.
        n = len(self.examples)
        i = int(rng.integers(n - int(self.last is not None)))
        if self.last is not None and i >= self.last:
            i += 1
        self.last = i
        row = self.examples[i]
        distances = np.linalg.norm(self.examples[:, 8:] - row[8:], axis=1)
        distances[i] = np.inf
        j = rng.choice(np.argsort(distances)[: min(4, n - 1)])
        blended = row + rng.uniform(0.12, 0.32) * (self.examples[j] - row)
        width, height, gap, base, center, left, after, before = blended[:8]
        path = blended[8:].reshape(-1, 2)
        path = (path - path.min(0)) / np.ptp(path, axis=0)
        sign = path * [width, height] + [0, base - height]
        return Heading(sign, gap, center, left, after, before)
