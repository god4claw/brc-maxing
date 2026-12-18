"""Writer-local shape modes, pen lifts and formula gestures for Studio 5."""

from functools import lru_cache
import json
from pathlib import Path
import numpy as np

from .hand_dynamics import MathMotion, PenSequence, WordMotion, _warp
from .placement import LineMotion
from .script import smooth
from .symbol_motion import SymbolMotion


@lru_cache(maxsize=1)
def _bank():
    source = Path(__file__).resolve().parents[1] / "models" / "georg-gestures.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    return {c: np.asarray(p) for c, p in data["context"].items()}, data["math"]


class ContextSequence(PenSequence):
    def __init__(self, seed, georg):
        super().__init__(seed, georg)
        self.previous = ""
        self.rhythm = 0.0
        self.local = np.random.default_rng([seed, 8932])

    def word(self, text):
        values = super().word(text).values
        # Only past tokens are available before wrapping. Compute this once
        # for all candidates, and apply actual line position after wrapping.
        new_phrase = not self.previous or self.previous.endswith((".", ":", "!", "?"))
        self.rhythm = (0.0 if new_phrase else 0.62 * self.rhythm) + self.local.uniform(
            -0.42, 0.42
        )
        tempo = self.rhythm + 0.15 * (len(text) > 7) - 0.14 * new_phrase
        self.previous = text
        return ContextWord(self.georg, values, text, tempo)


class ContextWord(WordMotion):
    gain = 0.55

    def __init__(self, georg, values, text, tempo):
        super().__init__(georg, values)
        self.text = text
        self.tempo = tempo

    def segment(self, start, end):
        return ContextWord(
            self.georg, self.values[start:end], self.text[start:end], self.tempo
        )

    def pe(self, i):
        # Sparse capital: borrow the lean and shoulder motion from the run.
        # Sample three distinct pen paths, without forcing a loop on a lift.
        a, b, lean, bend, taper, lift, bow = self.values[i]
        if bend > 0.14:
            return super().pe(i)
        left = 0.08 + 0.15 * lean
        right = 1.38 + 0.23 * a
        top = -1.98 + 0.13 * b
        end = -0.11 + 0.22 * lift
        if bend < -0.30:
            return [
                [
                    (left, 0.03),
                    (left - 0.12 * lean, -0.87),
                    (left + 0.05, top),
                    (left + 0.05, top),
                    (0.74, top + 0.17 * bow),
                    (right, top + 0.14 * taper),
                    (right, top + 0.14 * taper),
                    (right + 0.055, -0.78),
                    (right + 0.13 * taper, end),
                ]
            ]
        return [
            [(left, top + 0.11), (left - 0.1 * lean, -0.63), (left + 0.095, 0.03)],
            [
                (left - 0.13, top + 0.08),
                (0.44, top - 0.10 * bow),
                (right + 0.14, top + 0.14 * taper),
                (right + 0.14, top + 0.14 * taper),
                (right, -1.30),
                (right + 0.08 * lean, end),
            ],
        ]

    def controls(self, i, paths, mode):
        c = self.text[i]
        if c == "Я":
            return [
                [(x * 1.35, y * 1.85) for x, y in stroke] for stroke in self.ya(i)
            ], None
        if c == "я":
            return self.ya(i), None
        weights = _bank()[0].get(c)
        if weights is None or sum(map(len, paths)) != weights.shape[1]:
            return paths, mode
        prev = self.text[i - 1] if i else ""
        nxt = self.text[i + 1 : i + 2]
        context = [
            not prev,
            not nxt.isalpha(),
            prev in set("оеауы"),
            nxt in set("лтмия"),
        ]
        coeff = np.r_[context, 1.75 * self.values[i, :4]]
        delta = np.einsum("i,ijk->jk", coeff, weights)
        p = np.vstack(paths) + self.gain * np.clip(delta, -0.16, 0.16)
        return np.split(p, np.cumsum(list(map(len, paths)))[:-1]), mode

    def ya(self, i):
        a, b, c, d, e, f, g = self.values[i]
        # An upper bowl with a short diagonal exit into the stem. Matvey
        # often finishes the final я with a small continuous upward return.
        if self.georg and i and self.text[i - 1] in "илсавн" and f > -0.10:
            return [
                [
                    (0.04, -0.05),
                    (0.39, -0.45),
                    (0.82, -0.79),
                    (0.53, -1.03),
                    (0.16, -0.87),
                    (0.14, -0.48),
                    (0.56, -0.39),
                    (0.76, -0.88),
                    (0.75, -0.22),
                    (0.94, 0.06 + 0.09 * b),
                ]
            ]
        if self.georg:
            right = 0.78 + 0.12 * a
            return [
                [
                    (right, -0.82),
                    (0.52, -1.06),
                    (0.09, -0.87),
                    (0.03, -0.52),
                    (0.32, -0.44 + 0.09 * c),
                    (right, -0.69),
                    (0.49, -0.40),
                    (0.07, 0.01),
                ],
                [
                    (right - 0.10 * b, -0.94),
                    (right, -0.48),
                    (right + 0.14 + 0.12 * d, 0.06 + 0.09 * e),
                ],
            ]
        if i and self.text[i - 1] in "илсае" and g > -0.47:
            return [
                [
                    (0.02, -0.16),
                    (0.32, -0.34),
                    (0.68, -0.70),
                    (0.59, -1.05),
                    (0.26, -0.98),
                    (0.13, -0.54),
                    (0.43, -0.14),
                    (0.76, 0.02),
                    (0.98, -0.09 + 0.13 * b),
                ]
            ]
        return [
            [
                (0.80, -0.70),
                (0.57, -1.06),
                (0.10, -0.87),
                (0.09, -0.40),
                (0.62, -0.48),
                (0.82, -0.82),
                (0.07, -0.02),
            ],
            [(0.77, -0.91), (0.67, -0.29), (0.83, 0.02), (1.02, -0.05)],
        ]

    def letter(self, paths, i, token):
        if not self.georg and token in ("я", "Я"):
            # Preserve a capital's original height and baseline.
            upper = token == "Я"
            p = np.vstack(paths)
            anchor = np.quantile(p[:, 1], 0.95)
            paths = [
                smooth(np.asarray(line))
                * [
                    np.clip(np.ptp(p[:, 0]), 0.76, 1.48 if upper else 1.22),
                    np.clip(np.ptp(p[:, 1]), 0.76, 2.12 if upper else 1.14),
                ]
                + [0, anchor]
                for line in self.ya(i)
            ]
        paths = super().letter(paths, i, token)
        if not token.isalpha():
            return paths
        # Joint lean and pace for a short run. Keep every knot of a ligature.
        z = self.values[max(i - 1, 0) : i + len(token) + 1].mean(0)
        f = 1 if self.georg else 0.55
        transform = np.array(
            [
                [1 - f * (0.07 * self.tempo + 0.09 * z[2]), 0],
                [f * (0.10 * self.tempo + 0.13 * z[6]), 1 + 0.07 * f * z[3]],
            ]
        )
        return [p @ transform for p in paths]


class ContextLine(LineMotion):
    def apply(self, row, height):
        super().apply(row, height)
        if not row:
            return
        # Low-frequency vertical displacement. Identical x coordinates receive
        # identical shifts, including the two ends of a join and stacked marks.
        x = 0.0
        phase = self.rng.uniform(0, 2 * np.pi)
        rate = self.rng.uniform(0.36, 0.62)
        amp = (0.093 if self.georg else 0.070) / height
        slope = self.rng.uniform(-0.009, 0.009)
        for word in row:
            x += word.gap
            for p in word.paths:
                pos = x + p[:, 0]
                p[:, 1] += amp * np.sin(phase + pos * height * rate) + slope * pos
            x += word.width


def _stroke(x, y):
    return [[float(a), float(b), 0.5] for a, b in zip(x, y)]


class ContextMath(MathMotion):
    def __init__(self, seed, georg):
        super().__init__(seed, georg)
        self.pen = np.random.default_rng([seed, 8965])
        self.bars = SymbolMotion(seed + 9151, georg)
        self.previous = {}

    # For symbols with sparse references, shrink the fitted variations towards
    # the original trajectory. Match only strokes with the same control knots.
    prior_weight = {"x": 0.35, "d": 0.9}

    def form(self, c, strokes):
        prior = strokes
        if self.georg and c in _bank()[1]:
            options = _bank()[1][c]
            # Blend compatible trajectories only. A loop and an open return
            # have different topology and should never be averaged.
            candidates = [i for i in range(len(options)) if i != self.previous.get(c)]
            idx = int(self.pen.choice(candidates))
            self.previous[c] = idx
            a = options[idx]
            similar = [p for p in options if list(map(len, p)) == list(map(len, a))]
            b = similar[int(self.pen.integers(len(similar)))]
            mix = self.pen.uniform(0.04, 0.26)
            strokes = [
                (1 - mix) * np.asarray(p) + mix * np.asarray(q) for p, q in zip(a, b)
            ]
            weight = self.prior_weight.get(c, 0)
            if weight and list(map(len, prior)) == list(map(len, strokes)):
                strokes = [
                    (1 - weight) * p + weight * np.asarray(q)
                    for p, q in zip(strokes, prior)
                ]
        paths = super().form(c, strokes)
        if c in ("x", "y", "d", "+", "X", "Y", "D"):
            # Give each arm a different return while keeping the crossing
            # near its old location and the bowl continuous.
            z = self.detail.sample(("end", c), 7)
            paths = _warp(paths, z, 0.25 if self.georg and c == "d" else 0.78)
            if c in ("x", "+", "X") and len(paths) == 2:
                for p, sign in zip(paths, [-1, 1]):
                    t = np.linspace(-1, 1, len(p))
                    p += sign * np.outer(t * t, [0.088 * z[1], 0.097 * z[4]])
        elif c.isalpha() and paths:
            # Back off to the writer's common stroke field for rare symbols.
            z = self.detail.sample(("sparse", c), 7)
            paths = _warp(paths, z, 0.71 if self.georg else 0.44, cap=c.isupper())
        if c in {"=", "+", "-", "−", "<", ">", "≤", "≥"}:
            return self._operator(c, paths)
        return paths

    def _operator(self, c, paths):
        # Move the vertex and its two arms together, but vary the curvature
        # of each bar. Use length rather than the number of sampled points.
        result = []
        tilt, bow, left, right = self.bars.sample(c, 4)
        scale = 1.0 if self.georg else 0.83
        for i, line in enumerate(paths):
            p = np.array(line, float, copy=True)
            chord = p[-1] - p[0]
            span = np.linalg.norm(chord)
            if span < 1e-6:
                result.append(p)
                continue
            if len(p) == 2:
                p = np.linspace(*p, 9)
            t = np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()
            t = np.r_[0.0, t / t[-1]]
            if c in ("<", ">", "≤", "≥") and i == 0:
                # The vertex is fixed so the comparison direction stays clear.
                shape = 0.032 * left * np.sin(2 * np.pi * t)
            else:
                arm = left if i == 0 else right
                shape = (0.027 * bow + 0.031 * arm) * 4 * t * (1 - t)
                shape += (0.083 * tilt + 0.032 * arm) * (t - 0.5)
            p += np.outer(scale * shape, [-chord[1], chord[0]])
            result.append(p)
        return result

    def rule(self, left, right, y, unit, sample=None):
        path = np.array(super().rule(left, right, y, unit, sample))
        t = np.linspace(0, 1, len(path))
        tilt, bend, turn = self.bars.sample("rule", 3)
        span = min(right - left, 4.5 * unit)
        delta = (
            path[:, 1]
            - y
            + span
            * (
                0.067 * tilt * (t - 0.5)
                + 0.026 * bend * np.sin(t * np.pi)
                + 0.009 * turn * np.sin(2 * np.pi * t)
            )
        )
        limit = 0.16 * unit
        path[:, 1] = y + limit * np.tanh(delta / limit)
        return path.tolist()

    def root(self, box, end, unit, indexed=False, rise_limit=None):
        left, top, right, bottom = box
        w = right - left
        h = bottom - top
        a, b, c, d, e, f, g = self.detail.sample("root", 7)
        # A short root uses less of the tall MathJax ascender. Leave room
        # for the index and for the top of a nested radical.
        if not indexed and h < 2.45 * unit:
            top += 0.14 * unit
            h = bottom - top
        knee = 0.72 + 0.06 * a
        lead = 0.61 + 0.089 * b
        if indexed:
            knee = 0.82 + 0.025 * a
            lead = 0.78 + 0.026 * b
        if self.georg:
            # Almost horizontal entry and a rounded, sometimes quite deep
            # return. The tall stroke bows out above the bottom turn.
            back = 0.035 if indexed else 0.10 + 0.105 * c
            points = [
                (knee - 0.61, lead),
                (knee - 0.38, lead - 0.02),
                (knee - 0.26 - 0.11 * g, lead + 0.045),
                (knee - 0.22 - 0.105 * g, 0.93),
                (knee - 0.08 - 0.035 * g, 1.02),
                (knee, 0.985),
                (knee - 0.015, 0.74),
                (knee - back, 0.34),
                (knee - back, 0.07),
                (knee - back + 0.055, 0.02),
                (knee - back + 0.19, 0),
            ]
        else:
            # The diagonal goes down to a narrow curl, then reverses to
            # the left. The top shoulder rolls straight into the overbar.
            back = 0.054 if indexed else 0.24 + 0.094 * c
            points = [
                (knee - 0.44, lead + 0.036),
                (knee - 0.40, lead),
                (knee - 0.20, (lead + 1) / 2),
                (knee - 0.066, 0.984),
                (knee, 1.0),
                (knee + 0.02, 0.929),
                (knee - 0.024, 0.68),
                (knee - back, 0.19),
                (knee - back, 0.055),
                (knee - back + 0.036, 0.008),
                (knee - back + 0.15, 0),
            ]
        hook = smooth(np.asarray(points)) * [w, h] + [left, top]
        length = end - hook[-1, 0]
        t = np.linspace(0, 1, 48)
        x = hook[-1, 0] + t * length
        # A long stroke can dip and rise again. Constrain the inside of the
        # radical, where the bar could touch the exponent or numerator.
        span = min(length * 0.135, unit * 1.15, h * 0.44)
        tilt = (0.98 if self.georg else 0.54) * d - (0.49 if self.georg else 0.68)
        bow = (0.68 if self.georg else 0.32) * e + (0.09 if self.georg else 0.29)
        delta = span * (
            tilt * t
            + bow * np.sin(np.pi * t)
            + (0.25 if self.georg else 0.16) * f * np.sin(2 * np.pi * t)
        )
        ceiling = 0.14 * unit
        rise = 0.78 * unit
        if rise_limit is not None:
            rise = min(rise, max(1e-6, rise_limit))
        y = (
            top
            + rise * np.tanh(np.minimum(delta, 0) / rise)
            + ceiling * np.tanh(np.maximum(delta, 0) / ceiling)
        )
        path = np.vstack([hook, np.column_stack((x, y))[1:]])
        if not self.georg and g > -0.84:
            tip = min(0.52 * unit, 0.29 * h) * (0.82 + 0.27 * g)
            # Finish just outside the radicand with a short downward turn.
            turn = np.array([[0.087, 0], [0.105, 0.14], [0.041, 1]])
            path = np.vstack([path, path[-1] + turn * [unit, tip]])
        return _stroke(*path.T)

    def dots(self, box, unit, count, period=False):
        left, t, r, b = box
        out = []
        for i in range(count):
            x = left + (r - left) * (i + 0.5) / count
            y = b - 0.05 * unit if period else (t + b) / 2
            a, h, v, s = self.pen.uniform(-1, 1, 4)
            x += 0.03 * unit * a
            y += 0.048 * unit * h
            size = unit * (0.048 + 0.016 * s)
            out.append(
                _stroke(
                    [x - size, x, x + size],
                    [y - 0.52 * v * size, y + 0.38 * size, y + 0.64 * v * size],
                )
            )
        return out
