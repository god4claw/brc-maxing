"""Writer-specific stroke curves and placement for mathematical handwriting."""

import numpy as np
from .formulas import CheckedLayout
from scrawler.formula import (
    FormulaWriter,
    class_of,
    LINE_MARKS,
    DOTS,
    VERTICAL_BARS,
    DOT_ACCENTS,
)

# Normalised control polygons, not scans. Each tuple starts a separate stroke.
LANDMARKS = {
    "y": [
        [
            (0, 0.08),
            (-0.04, 0.24),
            (0.08, 0.38),
            (0.34, 0.32),
            (0.45, 0.17),
            (0.40, 0.02),
            (0.26, 0.05),
            (0.22, 0.25),
            (0.37, 0.73),
            (0.32, 0.94),
            (0.17, 0.99),
            (0.05, 0.87),
            (0.14, 0.72),
            (0.48, 0.57),
        ]
    ],
    "c": [
        [
            (0.8, 0.22),
            (0.64, 0.02),
            (0.31, 0.1),
            (0.1, 0.42),
            (0.02, 0.85),
            (0.3, 0.99),
            (0.84, 0.86),
        ]
    ],
    "o": [
        [
            (0.65, 0.12),
            (0.39, 0.02),
            (0.1, 0.28),
            (0.02, 0.78),
            (0.22, 0.99),
            (0.57, 0.94),
            (0.85, 0.65),
            (0.88, 0.27),
            (0.67, 0.07),
            (0.38, 0.09),
        ]
    ],
    "s": [
        [
            (0.61, 0.24),
            (0.48, 0.02),
            (0.19, 0.04),
            (0.08, 0.26),
            (0.27, 0.44),
            (0.56, 0.62),
            (0.63, 0.91),
            (0.39, 0.99),
            (0.04, 0.85),
        ]
    ],
    "x": [
        [(0, 0.05), (0.36, 0.37), (0.87, 1)],
        [(0.05, 0.94), (0.45, 0.47), (0.87, 0)],
    ],
    "C": [
        [
            (0.83, 0.14),
            (0.76, 0),
            (0.40, 0.01),
            (0.17, 0.22),
            (0.02, 0.58),
            (0.04, 0.93),
            (0.27, 1),
            (0.85, 0.96),
        ]
    ],
    "1": [
        [
            (0, 0.78),
            (0.20, 0.64),
            (0.42, 0.27),
            (0.40, 0.04),
            (0.32, 0.11),
            (0.34, 0.46),
            (0.44, 0.93),
            (0.52, 1),
        ]
    ],
    "2": [
        [
            (0.01, 0.36),
            (0.04, 0.12),
            (0.23, 0.01),
            (0.42, 0.1),
            (0.49, 0.39),
            (0.28, 0.76),
            (0.04, 0.98),
            (0.17, 0.82),
            (0.52, 0.81),
            (0.86, 0.95),
        ]
    ],
}


# Fallback strokes for handwritten algebra. Keep dots and relation bars
# separate even at index size. The adapter can override any one of these.
ALGEBRA = {
    "≡": [
        [(0.01, 0.02), (1.6, 0)],
        [(0.04, 0.43), (1.62, 0.42)],
        [(0, 0.88), (1.65, 0.84)],
    ],
    "−": [[(0, 0.02), (0.52, 0.04), (1.1, 0)]],
    "≠": [
        [(0, 0.34), (1.12, 0.28)],
        [(0.03, 0.73), (1.12, 0.69)],
        [(0.85, 0), (0.32, 1)],
    ],
    "×": [[(0, 0), (0.46, 0.49), (0.93, 1)], [(0, 1), (0.47, 0.45), (1, 0.01)]],
    "<": [[(1, 0), (0, 0.49), (0, 0.49), (0.98, 1)]],
    ">": [[(0, 0), (1, 0.49), (1, 0.49), (0.03, 1)]],
    "≤": [[(0.92, 0), (0, 0.35), (0, 0.35), (0.95, 0.71)], [(0.01, 1), (0.94, 0.96)]],
    "≥": [
        [(0, 0), (0.93, 0.33), (0.93, 0.33), (0.02, 0.69)],
        [(0.02, 0.99), (0.95, 0.95)],
    ],
    "∈": [
        [(0.85, 0.03), (0.45, 0), (0.09, 0.18), (0, 0.64), (0.23, 1), (0.89, 0.93)],
        [(0.04, 0.49), (0.76, 0.45)],
    ],
    "∑": [
        [
            (0.72, 0.06),
            (0.23, 0),
            (0, 0.05),
            (0, 0.05),
            (0.5, 0.44),
            (0.5, 0.44),
            (0.02, 0.93),
            (0.02, 0.98),
            (0.72, 0.94),
        ]
    ],
    "∞": [
        [
            (0.94, 0.5),
            (0.58, 0.03),
            (0.22, 0),
            (0, 0.45),
            (0.13, 0.92),
            (0.52, 0.98),
            (1.28, 0.07),
            (1.67, 0),
            (1.86, 0.53),
            (1.68, 0.95),
            (1.35, 1),
            (0.94, 0.5),
        ]
    ],
    "!": [[(0, 0), (0.06, 0.68)], [(0.07, 0.95), (0.09, 1)]],
    ",": [[(0.25, 0), (0.34, 0.45), (0.03, 1)]],
    "i": [[(0.03, 0.39), (0.02, 0.86), (0.14, 1)], [(0, 0), (0.03, 0.05)]],
    "j": [[(0.29, 0.29), (0.35, 0.87), (0.21, 1), (0, 0.86)], [(0.28, 0), (0.3, 0.04)]],
    "v": [[(0, 0.06), (0.25, 0.91), (0.38, 1), (0.9, 0)]],
    "u": [
        [
            (0, 0.05),
            (0.05, 0.83),
            (0.31, 1),
            (0.75, 0.39),
            (0.83, 0),
            (0.76, 0.61),
            (0.9, 0.97),
        ]
    ],
    "k": [
        [(0, 0), (0.07, 1)],
        [(0.47, 0.33), (0.05, 0.65), (0.21, 0.62), (0.59, 0.97)],
    ],
    "t": [[(0.17, 0), (0.24, 0.9), (0.4, 1), (0.55, 0.92)], [(0, 0.37), (0.57, 0.3)]],
    "e": [
        [
            (0, 0.65),
            (0.57, 0.46),
            (0.75, 0.09),
            (0.33, 0),
            (0.04, 0.39),
            (0.1, 0.87),
            (0.45, 1),
            (0.97, 0.85),
        ]
    ],
    "r": [[(0, 0.1), (0.11, 1), (0.08, 0.49), (0.36, 0.01), (0.67, 0.12)]],
    "m": [
        [
            (0, 0.13),
            (0.09, 1),
            (0.12, 0.47),
            (0.45, 0),
            (0.65, 0.04),
            (0.62, 0.94),
            (0.76, 0.46),
            (1.08, 0),
            (1.27, 0.09),
            (1.36, 0.94),
        ]
    ],
    "a": [
        [
            (0.79, 0.21),
            (0.49, 0),
            (0.08, 0.31),
            (0, 0.81),
            (0.24, 1),
            (0.68, 0.61),
            (0.77, 0.02),
            (0.7, 0.58),
            (0.91, 1),
        ]
    ],
    "b": [
        [
            (0, 0),
            (0.04, 1),
            (0.03, 0.55),
            (0.41, 0.32),
            (0.67, 0.56),
            (0.54, 0.92),
            (0.1, 1),
        ]
    ],
    "g": [
        [
            (0.48, 0.16),
            (0.31, 0),
            (0.06, 0.14),
            (0, 0.48),
            (0.24, 0.51),
            (0.46, 0.12),
            (0.44, 0.04),
            (0.56, 0.85),
            (0.32, 1),
            (0.07, 0.88),
        ]
    ],
    "f": [
        [(0.47, 0.09), (0.35, 0), (0.13, 0.11), (0.11, 0.77), (0.06, 1)],
        [(0, 0.41), (0.41, 0.38)],
    ],
    "R": [
        [
            (0.05, 1),
            (0, 0.04),
            (0.48, 0),
            (0.68, 0.25),
            (0.49, 0.5),
            (0.07, 0.55),
            (0.23, 0.54),
            (0.75, 1),
        ]
    ],
}


def variant(controls_by_stroke, rng, jitter=0.019):
    answer = []
    for controls in controls_by_stroke:
        pts = np.asarray(controls, float)
        pts += rng.normal(0, jitter, pts.shape)
        for _ in range(2):
            a, b = pts[:-1], pts[1:]
            pts = np.vstack(
                [
                    pts[0],
                    np.stack(
                        [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], axis=1
                    ).reshape(-1, 2),
                    pts[-1],
                ]
            )
        answer.append([[float(x), float(y), 0.0, 0.5] for x, y in pts])
    return {"strokes": answer}


class GeorgFormula(CheckedLayout, FormulaWriter):
    curves = {}

    def _variants(self, classes, rng, k=1):
        # Only send uncovered symbols to diffusion. The base picker still
        # checks the candidates. MathJax draws its own bars and dots.
        templates = {**LANDMARKS, **ALGEBRA, **self.curves}
        if getattr(self, "_loop_l", False):
            # Feed the loop through normal glyph placement so a following
            # parenthesis and its subscript can see this letter's bounds.
            templates["l"] = [
                [
                    (0, 0.73),
                    (0.32, 0.43),
                    (0.51, 0.15),
                    (0.48, 0.02),
                    (0.36, 0),
                    (0.21, 0.14),
                    (0.09, 0.47),
                    (0.08, 0.81),
                    (0.15, 0.97),
                    (0.32, 1),
                    (0.52, 0.88),
                ]
            ]
        if "O" in templates and "0" not in templates:
            # Scrawler uses the same class for capital O and digit zero.
            templates = {**templates, "0": templates["O"]}
        ignore = set(LINE_MARKS) | set(DOTS) | set(VERTICAL_BARS) | set(DOT_ACCENTS)
        missing = [
            (i, c)
            for i, c in enumerate(classes)
            if c not in templates and c not in ignore
        ]
        result = [
            variant(templates[c], rng, 0.012 if c in self.curves else 0.019)
            if c in templates
            else {"strokes": []}
            for c in classes
        ]
        if missing:
            samples = super()._variants([c for _, c in missing], rng, k)
            for (i, _), sample in zip(missing, samples, strict=True):
                result[i] = sample
        return result

    def _own_marks(self, glyphs, rng):
        # NFKC maps blackboard bold to ASCII. Preserve the double stroke
        # on number sets where a plain Z can be mistaken for the digit 2.
        from scrawler.formula import LAYOUT_SCALE

        distinct = {
            "2124": [[(0, 0), (1, 0), (0, 1), (1, 1)], [(0.82, 0), (-0.18, 1)]],
            "211D": [
                [
                    (0.02, 1),
                    (0.02, 0),
                    (0.56, 0),
                    (0.86, 0.06),
                    (0.92, 0.24),
                    (0.86, 0.4),
                    (0.56, 0.49),
                    (0.2, 0.49),
                ],
                [(0.2, 0), (0.2, 1)],
                [(0.48, 0.5), (1, 1)],
            ],
        }
        remaining, marks = [], []
        for g in glyphs:
            if g["c"] not in distinct:
                remaining.append(g)
                continue
            x, y, r, b = np.asarray(g["bbox"]) * LAYOUT_SCALE
            for line in distinct[g["c"]]:
                q = np.asarray(line, dtype=float)
                q += rng.normal(0, 0.012, q.shape)
                q = q * [r - x, b - y] + [x, y]
                # Dense segments keep sharp corners through nib smoothing.
                q = np.vstack(
                    [np.linspace(u, v, 6, endpoint=False) for u, v in zip(q, q[1:])]
                    + [q[-1:]]
                )
                marks.append([[float(u), float(v), 0.5] for u, v in q])
        other, extra = super()._own_marks(remaining, rng)
        return other, extra + marks

    def _calibrate(self, glyphs):
        # Preserve the script anchors. Tall loops are limited inside
        # fractions so that a descender cannot cross the fraction rule.
        bars = [g["bbox"] for g in glyphs if g["c"] == "BAR"]
        for g in glyphs:
            if g["c"] in {"BAR", "TEXT"}:
                continue
            c = class_of(g["c"])
            b = g["bbox"]
            height = b[3] - b[1]
            if c == "y":
                above = any(
                    left <= (b[0] + b[2]) / 2 <= r and 0 <= t - b[3] < height * 0.8
                    for left, t, r, _ in bars
                )
                if above:
                    b[1] -= height * 0.17
                    b[3] -= height * 0.17
                else:
                    b[3] += height * 0.37
                b[1] -= height * 0.06
            elif c == "ξ" and "ξ" in self.curves and height > 850 and not bars:
                # The long descending loop needs space. Keep MathJax's box
                # for scripts, fractions and vertically stacked expressions.
                if not any(
                    other is not g
                    and other["bbox"][0] < b[2]
                    and other["bbox"][2] > b[0]
                    for other in glyphs
                ):
                    b[1] -= 0.12 * height
                    b[3] += 0.28 * height
            elif c == "0" and height > 500:
                # The sample writes zeros flatter than D or O.
                b[1] += height * 0.11
                b[3] -= height * 0.02
            elif c in "ABDEFR" and height > 500:
                b[1] -= 0.12 * height
            elif c == ".":
                b[0] += 72
                b[2] += 72
                b[1] += 48
                b[3] += 48
            elif c == "=":
                b[1] -= 0.08 * height
                b[3] += 0.08 * height

    def _compose_layout(self, glyphs, rng):
        if self.curves:
            self._calibrate(glyphs)
        # A previous collision correction can move a digit past the next
        # digit's centre. For a plain integer the reading order is unambiguous.
        # NFKC maps both italic l and script ell to l. Use the writer's
        # straight upright l for expressions like ln x without a variable l.
        self._loop_l = any(g["c"] in {"1D459", "2113"} for g in glyphs)
        self._integer = len(glyphs) > 1 and all(
            g["c"] in {"30", "31", "32", "33", "34", "35", "36", "37", "38", "39"}
            for g in glyphs
        )
        try:
            return super()._compose_layout(glyphs, rng)
        finally:
            self._integer = False
            self._loop_l = False

    def _push_right(self, strokes, placed):
        if not self._integer or not placed or not strokes:
            return super()._push_right(strokes, placed)
        from scrawler.formula import X_HEIGHT

        left = min(path[:, 0].min() for path in strokes)
        shift = max(box[2] for box in placed) + 0.21 * X_HEIGHT - left
        if shift > 0:
            for path in strokes:
                path[:, 0] += shift
            self.stats["pushed"] += 1
