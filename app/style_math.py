"""Shape priors for five recurring math symbols from the labelled formula examples."""

import numpy as np
from scrawler.formula import FormulaWriter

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


def variant(name, rng):
    answer = []
    for controls in LANDMARKS[name]:
        pts = np.asarray(controls, float)
        pts += rng.normal(0, 0.019, pts.shape)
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


class GeorgFormula(FormulaWriter):
    def _variants(self, classes, rng, k=1):
        # Keep the original classifier, layout, collision checks and script scaling.
        normal = super()._variants(classes, rng, k)
        return [
            variant(c, rng) if c in LANDMARKS else q for c, q in zip(classes, normal)
        ]

    def _compose_layout(self, glyphs, rng):
        # A previous collision correction can move a digit past the next
        # digit's centre. For a plain integer the reading order is unambiguous.
        self._integer = len(glyphs) > 1 and all(
            48 <= int(g["c"], 16) <= 57 for g in glyphs
        )
        try:
            return super()._compose_layout(glyphs, rng)
        finally:
            self._integer = False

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
