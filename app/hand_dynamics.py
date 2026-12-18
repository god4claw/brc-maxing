"""Smooth variations of whole gestures, sampled once per occurrence."""

import numpy as np

from .symbol_motion import SymbolMotion


def _warp(paths, z, strength, *, cap=False):
    """Use one continuous map for all strokes, including shared endpoints."""
    p = np.concatenate(paths)
    width, height = np.ptp(p, 0)
    if min(width, height) < 1e-6:
        return paths
    x, y = ((p - p.min(0)) / (width, height)).T
    u, v = x - 0.5, y - 0.5
    a, b, lean, bend, taper, lift, bow = z
    # A single broad bend, with a different taper at the top and bottom.
    # Limit horizontal excursion for tall stems and thin brackets.
    dx = width * (0.105 * a * u + 0.16 * taper * u * v)
    dx += min(height, 1.6 * width) * (0.104 * lean * v + 0.044 * bend * (1 - 4 * v * v))
    dy = height * (
        0.073 * b * v
        + 0.069 * lift * u
        + (0.088 if cap else 0.046) * bow * (1 - 4 * u * u)
    )
    q = p + strength * np.column_stack((dx, dy))
    return np.split(q, np.cumsum(list(map(len, paths)))[:-1])


class PenSequence:
    """One history per document. Rejected candidates do not change the next word."""

    def __init__(self, seed, georg):
        self.rng = np.random.default_rng([seed, 7463])
        self.georg = georg
        self.last = {}

    def word(self, text):
        values = []
        pace = self.rng.uniform(-1, 1, 7)
        for c in text:
            prev = self.last.get(c)
            for _ in range(6):
                z = 0.8 * self.rng.uniform(-1, 1, 7) + 0.2 * pace
                if prev is None or np.linalg.norm(z[2:] - prev[2:]) > 1.05:
                    break
            self.last[c] = z
            values.append(z)
            pace = 0.56 * pace + 0.44 * z
        return WordMotion(self.georg, np.array(values))


class WordMotion:
    def __init__(self, georg, values):
        self.georg = georg
        self.values = values

    def segment(self, start, end):
        return WordMotion(self.georg, self.values[start:end])

    def pe(self, i):
        # Georg's tablet П has a loop on the left. In the handwritten
        # "При" the same return is narrow and the right leg ends earlier.
        a, b, lean, bend, taper, lift, bow = self.values[i]
        loop = 0.31 + 0.245 * bend
        end = -0.15 + 0.25 * lift
        right = 1.36 + 0.23 * a
        top = -2.04 + 0.19 * bow
        return [
            [
                (0.10, -1.90),
                (0.12, -0.60),
                (0.16, 0.02),
                (0.16 + loop * 0.82, -0.03),
                (0.16 + loop, -0.67),
                (0.19 + loop * 0.46, -1.51),
                (0.04, -2.10),
                (0.41, -2.01 + 0.15 * b),
                (0.97, -2.02 + 0.11 * b),
                (right + 0.16, top),
                (right, top + 0.15),
                (right + 0.09 * lean, -1.08),
                (right + 0.14 * taper, end),
            ]
        ]

    def letter(self, paths, i, token):
        if not token[0].isalnum():
            return paths
        cap = token[0].isupper()
        strength = 0.70 * (1.26 if cap else 1.0)
        if self.georg:
            strength = 1.26 if cap else 0.65
        if len(token) == 1:
            letter = _warp(paths, self.values[i], strength, cap=cap)
            if self.georg and token.islower():
                # Neighbouring movements share part of their vertical offset.
                # Move before joining so the exit meets the next stroke.
                current = self.values[i]
                before = self.values[max(i - 1, 0)]
                after = self.values[min(i + 1, len(self.values) - 1)]
                local = 0.72 * current + 0.18 * before + 0.10 * after
                center = np.vstack(letter).mean(0)
                scale = [1.0, 1 + 0.084 * local[3]]
                shift = [0.0, 0.1992 * local[1]]
                letter = [(q - center) * scale + center + shift for q in letter]
            return letter
        # A learned ligature may contain the entire opening "Про". Blend
        # adjacent fields in space, keeping the original joining stroke.
        p = np.concatenate(paths)
        lo = p.min(0)
        w, h = np.ptp(p, 0)
        if min(w, h) < 1e-6:
            return paths
        count = len(token)
        t = (p[:, 0] - lo[0]) / w * count
        v = (p[:, 1] - lo[1]) / h - 0.5
        centres = np.arange(count) + 0.5
        weights = np.exp(-3.3 * (t[:, None] - centres) ** 2)
        weights /= weights.sum(1, keepdims=True)
        a, b, lean, bend, taper, lift, bow = (weights @ self.values[i : i + count]).T
        dx = (w / count) * (
            0.074 * a
            + 0.104 * lean * v
            + 0.061 * bend * (1 - 4 * v * v)
            + 0.14 * taper * v
        )
        dy = h * (0.082 * b * v + 0.045 * lift + 0.052 * bow * np.cos(np.pi * t))
        q = p + strength * np.column_stack((dx, dy))
        return np.split(q, np.cumsum(list(map(len, paths)))[:-1])


# Georg's short return can turn inward, just overlap the shoulder, or
# disappear altogether on a rounded zero. Coordinates are in cap heights.
_ZERO_FORMS = (
    [
        (0.36, 0.40),
        (0.14, 0.15),
        (0.3, -0.05),
        (0.66, 0.10),
        (0.91, 0.54),
        (0.64, 0.88),
        (0.20, 1.05),
        (-0.02, 0.82),
        (0.02, 0.44),
        (0.22, 0.23),
    ],
    [
        (0.25, 0.32),
        (0.18, 0.13),
        (0.43, -0.02),
        (0.77, 0.23),
        (0.86, 0.58),
        (0.55, 0.88),
        (0.08, 1.07),
        (-0.02, 0.85),
        (0.04, 0.26),
        (0.37, 0.02),
    ],
    [
        (0.14, 0.24),
        (0.02, 0.25),
        (0.01, 0.58),
        (0.17, 0.99),
        (0.44, 1.02),
        (0.75, 0.72),
        (0.80, 0.27),
        (0.59, -0.02),
        (0.28, 0.04),
        (0.05, 0.23),
    ],
)


class MathMotion(SymbolMotion):
    """Keep mathematical symbols distinct from the Cyrillic text alphabet."""

    def __init__(self, seed, georg):
        super().__init__(seed, georg)
        self.detail = SymbolMotion(seed + 7139, georg)
        self.spacing_rng = np.random.default_rng([seed, 7465])

    def form(self, c, strokes):
        strokes = super().form(c, strokes)
        z = self.detail.sample(c, 7)
        if self.georg and c == "0":
            # Keep the original open shoulder among the alternatives.
            options = (*_ZERO_FORMS, strokes[0])
            choices = [i for i in range(len(options)) if i != self.last.get("zero")]
            index = int(self.detail.rng.choice(choices))
            self.last["zero"] = index
            return _warp([np.asarray(options[index])], z, 0.9)
        if self.georg and c in "()":
            # Round or shallow, with independently varying top and bottom
            # returns. Do not bend both sides of a pair the same way.
            a, b, d, e, f, g, h = z
            width = 0.21 * (1 + 0.29 * a)
            points = np.array(
                [
                    [width * (0.84 + 0.23 * b), 0],
                    [width * (0.23 + 0.16 * d), 0.125 + 0.04 * e],
                    [0, 0.41 + 0.14 * f],
                    [width * (0.06 + 0.05 * d), 0.80 + 0.064 * g],
                    [width * (0.46 + 0.24 * h), 0.925],
                    [width * (0.92 + 0.19 * e), 1],
                ]
            )
            if c == ")":
                points[:, 0] = width - points[:, 0]
            return _warp([points], z, 0.75)
        if c in {"=", "≠", "≤", "≥", "∫", "<", ">"}:
            return strokes
        if c in {"−", "-"}:
            p = np.asarray(strokes[0])
            bar = np.linspace(p[0], p[-1], 8)
            t = np.linspace(-0.5, 0.5, len(bar))
            bar[:, 1] += np.ptp(p[:, 0]) * (
                0.06 * z[1] * t + 0.025 * z[2] * (1 - 4 * t * t)
            )
            return [bar]
        strength = 1.2 if self.georg else 0.86
        return _warp(strokes, z, strength, cap=c.isupper())

    def rule(self, left, right, y, unit, sample=None):
        a, b, c, d = self.detail.sample("fraction", 4)
        width = right - left
        span = min(width, unit * 2.7)
        t = np.linspace(0, 1, 25)
        v = 0.049 * a * (t - 0.5) + 0.023 * b * (4 * t * (1 - t))
        if sample is not None:
            v += 0.48 * np.interp(t, np.linspace(0, 1, len(sample)), sample)
        x = left + t * width + span * 0.033 * ((1 - t) * c + t * d)
        return [
            [float(i), float(j), 0.5]
            for i, j in zip(x, y + span * np.clip(v, -0.043, 0.043))
        ]

    def division(self, code, box, unit):
        left, top, right, bottom = box
        a, b, c, d = self.detail.sample(code, 4)
        t = np.linspace(0, 1, 15)
        mid = (top + bottom) / 2
        w = right - left
        if code == "2F":
            x = left + w * (
                t + 0.051 * a * (1 - 4 * (t - 0.5) ** 2) + 0.055 * b * (t - 0.5)
            )
            return [
                [
                    [float(i), float(j), 0.5]
                    for i, j in zip(x, bottom - t * (bottom - top))
                ]
            ]
        result = []
        if code == "F7":
            result.append(self.rule(left, right, mid, unit))
        radius = 0.048 * unit
        for sign in (-1, 1):
            x = (left + right) / 2 + unit * 0.035 * (a + sign * b)
            y = mid + sign * (bottom - top) * (0.39 + 0.029 * c) + unit * 0.024 * d
            result.append(
                [
                    [x - radius, y, 0.5],
                    [x, y + radius * 0.42, 0.5],
                    [x + radius, y, 0.5],
                ]
            )
        return result
