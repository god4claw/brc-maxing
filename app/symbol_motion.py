"""Small, smooth gesture changes per occurrence, with a document-local history."""

import numpy as np

# Sparse control points from notebook headings. Short inward starts and low
# shoulders are characteristic here. The number sits close to the last upstroke.
NUMBERS = (
    [
        (0, 0.87),
        (0.12, 0.52),
        (0.18, 0.02),
        (0.22, 0.06),
        (0.29, 0.83),
        (0.42, 1),
        (0.56, 0.82),
        (0.69, 0),
    ],
    [
        (0, 1),
        (0.10, 0.77),
        (0.14, 0.07),
        (0.16, 0.01),
        (0.24, 0.51),
        (0.46, 0.79),
        (0.56, 0.52),
        (0.61, 0),
    ],
    [
        (0, 0.97),
        (0.12, 0.34),
        (0.11, 0),
        (0.17, 0.13),
        (0.23, 0.66),
        (0.42, 0.88),
        (0.53, 0.71),
        (0.63, 0.04),
    ],
    [
        (0, 1),
        (0.1, 0.77),
        (0.11, 0.08),
        (0.20, 0.03),
        (0.29, 0.8),
        (0.46, 0.97),
        (0.59, 0.68),
        (0.62, 0),
    ],
)
# Stem, shoulder and return vary as one movement. Formula P is narrower
# than a Cyrillic initial in running text.
BOWLS = (
    [
        (0.13, 1),
        (0.08, 0.51),
        (0.01, 0.08),
        (0.05, 0),
        (0.29, 0.02),
        (0.44, 0.30),
        (0.46, 0.58),
        (0.34, 0.66),
        (0.12, 0.55),
    ],
    [
        (0.06, 0.97),
        (0.10, 1),
        (0.08, 0.59),
        (0.02, 0.17),
        (0.11, 0.02),
        (0.22, 0),
        (0.41, 0.19),
        (0.50, 0.57),
        (0.36, 0.73),
        (0.09, 0.62),
    ],
    [
        (0.12, 1),
        (0.084, 0.27),
        (0.04, 0.03),
        (0.16, 0.15),
        (0.18, 0.01),
        (0.32, 0.02),
        (0.49, 0.39),
        (0.41, 0.65),
        (0.25, 0.68),
        (0.1, 0.56),
    ],
    [
        (0.04, 1),
        (0.01, 0.19),
        (0.04, 0.01),
        (0.21, 0),
        (0.37, 0.11),
        (0.52, 0.42),
        (0.47, 0.59),
        (0.33, 0.63),
        (0.06, 0.52),
    ],
)


def notebook_number(digits, rng, last):
    from .script import smooth

    points = np.concatenate(digits)
    height = np.ptp(points[:, 1])
    i = int(rng.choice([j for j in range(len(NUMBERS)) if j != last]))
    q = np.asarray(NUMBERS[i])
    q[:, 0] += rng.uniform(-0.11, 0.07) * q[:, 1]
    q *= np.array([rng.uniform(0.85, 1.09), rng.uniform(0.96, 1.22)]) * height
    q += [
        -q[:, 0].min(),
        points[:, 1].max() - q[:, 1].max() + rng.uniform(-0.18, 0.025) * height,
    ]
    dx = q[:, 0].max() + rng.uniform(0.13, 0.34) * height - points[:, 0].min()
    return [smooth(q), *(p + [dx, 0] for p in digits)], i


class SymbolMotion:
    def __init__(self, seed, georg):
        self.georg = georg
        self.rng = np.random.default_rng([seed, 6061])
        self.last = {}
        self.level = 0.0

    def capital(self):
        bowl = self.form("P", [BOWLS[0]])[0]
        return [bowl * [self.rng.uniform(2.1, 2.65), 1.98] - [0, 1.98]]

    def sample(self, key, amount):
        # Discourage consecutive near-identical gestures without alternating
        # mechanically. Never consume the diffusion or text random streams.
        previous = self.last.get(key)
        for _ in range(5):
            z = self.rng.uniform(-1, 1, amount)
            if previous is None or np.linalg.norm(z - previous) > 0.65:
                break
        self.last[key] = z
        return z

    def position(self, boxes, class_of):
        # Keep script anchors, stacked fractions and radicals intact. Only
        # move the operator within free vertical space at this x coordinate.
        self.level = 0.0
        for g in boxes:
            if g["c"] in {"BAR", "TEXT"}:
                continue
            c = class_of(g["c"])
            if c not in {"=", "<", ">", "≤", "≥", "∫", "P", "+", "−", "≠"}:
                continue
            b = g["bbox"]
            x, y, r, t = b
            h = t - y
            if h <= 0 or r <= x:
                continue
            if any(
                other is not g and other["bbox"][0] < r and other["bbox"][2] > x
                for other in boxes
            ):
                continue
            lift, height, width = self.sample(("box", c), 3)
            self.level = self.level * 0.55 + 0.45 * lift
            # MathJax units. Keep the same bounds on both sides of small signs.
            unit = min(
                450.0, max(0.0, r - x) * 1.12, h * (2.5 if c in {"=", "−"} else 1.65)
            )
            scale = 1 if self.georg else 0.78
            reach = 0.11 if c == "∫" else 0.19
            dy = unit * reach * scale * (0.78 * lift + 0.37 * self.level)
            dh = h * height * scale * (0.028 if c == "∫" else 0.064)
            dw = (r - x) * width * 0.057 * scale
            b[:] = [x - dw, y + dy - dh, r + dw, t + dy + dh]

    def form(self, c, strokes):
        if c not in {"P", "=", "<", ">", "≤", "≥", "∫", "+", "−"}:
            return strokes
        if c == "P" and self.georg:
            choices = [i for i in range(len(BOWLS)) if i != self.last.get("bowl")]
            i = int(self.rng.choice(choices))
            self.last["bowl"] = i
            bowl = BOWLS[i]
            if i in (1, 2):
                # The return occasionally retraces the stem through a narrow
                # lower loop, with a small lead-in at the shoulder.
                if i == 1:
                    lead = [
                        (0.064, 0.28),
                        (0.06, 0.55),
                        (0.128, 0.90),
                        (0.085, 1.04),
                        (0.016, 0.94),
                        (0.026, 0.56),
                    ]
                else:
                    lead = [
                        (0.071, 0.56),
                        (0.159, 0.86),
                        (0.10, 1.04),
                        (0.03, 0.94),
                        (0.032, 0.44),
                    ]
                bowl = lead + list(bowl[3 if i == 1 else 2 :])
            strokes = [bowl]
        a, b, d, e = self.sample(c, 4)
        if c == "=" and self.georg and len(strokes) == 2:
            # Both relative lengths occur. Interpolate the two endpoints
            # before applying the common slant and curvature.
            strokes = [np.linspace(p[0], p[-1], 8) for p in strokes]
            for sign, bar in zip((-1, 1), strokes):
                centre = bar[:, 0].mean()
                bar[:, 0] = centre + (bar[:, 0] - centre) * (1 - sign * 0.12)
        elif c in {"<", ">", "≤", "≥"} and len(strokes[0]) == 4:
            # Subdivide each arm while preserving the sharp vertex.
            s, p, q, t = strokes[0]
            arms = np.concatenate([np.linspace(s, p, 6), np.linspace(q, t, 6)])
            arms[:, 1] += 0.035 * a * np.sin(np.linspace(0, 2 * np.pi, len(arms)))
            strokes = [arms, *strokes[1:]]
        pts = np.concatenate(strokes)
        w, h = np.ptp(pts, 0)
        if min(w, h) < 1.0e-5:
            return strokes
        start = pts.min(0)
        x, y = ((pts - start) / [w, h]).T
        u = x - 0.5
        v = y - 0.5
        if c == "∫":
            # Bend the stem once and change both hooks continuously.
            x = (
                x * (1 + 0.14 * a)
                + 0.17 * b * (1 - 4 * v * v)
                + 0.14 * d * v
                + 0.13 * e * (v**3 * 8)
            )
        elif c == "P":
            x = x * (1 + 0.14 * a) + 0.1 * b * v + 0.09 * e * (1 - 4 * v * v)
            y = y + d * 0.078 * (1 - 4 * v * v) * x
        elif c == "=":
            # One slant, unequal bar lengths and independent shallow bows.
            # Fit to a single frame, without moving the two bars into contact.
            x = x + (0.42 if self.georg else 0.22) * a * u * v + 0.12 * b * v
            y = y + 0.16 * d * u + (0.085 * e + 0.12 * a * v) * (1 - 4 * u * u)
        elif c in {"<", ">", "≤", "≥"}:
            x = x * (1 + 0.155 * a) + 0.12 * d * v
            y = y + (0.115 if c in "<>" else 0.066) * b * (1 - 4 * v * v) + 0.09 * e * u
        else:
            x = x + 0.066 * a * v
            y = y + 0.065 * b * u + 0.04 * d * (1 - 4 * u * u)
        out = np.column_stack([x * w, y * h]) + start
        return np.split(out, np.cumsum(list(map(len, strokes)))[:-1])
