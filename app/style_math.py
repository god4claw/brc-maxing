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
    "⊆": [
        [
            (1, 0),
            (0.44, 0.01),
            (0.14, 0.06),
            (0.01, 0.24),
            (0, 0.49),
            (0.12, 0.65),
            (0.4, 0.73),
            (0.97, 0.71),
        ],
        [(0.01, 1), (0.98, 0.98)],
    ],
    "⊇": [
        [
            (0, 0.02),
            (0.56, 0),
            (0.86, 0.06),
            (0.99, 0.24),
            (1, 0.49),
            (0.88, 0.65),
            (0.6, 0.71),
            (0.03, 0.73),
        ],
        [(0.02, 1), (0.99, 0.98)],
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
        pts = np.array(controls, float, copy=True)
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
    motion = None
    curves = {}
    math_variants = {}
    math_functions = {}
    derivatives = {}
    math_rules = ()
    math_spacing = ()
    compact_limits = False
    monoline = False

    def _next_form(self, name, forms, rng):
        # This history belongs to one document. Draw uniformly excluding
        # the previous form, without mutating the shared style.
        if not hasattr(self, "_last_form"):
            self._last_form = {}
        previous = self._last_form.get(name)
        if previous is None or len(forms) == 1:
            i = int(rng.integers(len(forms)))
        else:
            i = int(rng.integers(len(forms) - 1))
            i += int(i >= previous)
        self._last_form[name] = i
        return forms[i]

    def _operator_spaces(self, glyphs, rng):
        # Shift complete columns only. A fraction, radical or script spanning
        # the cut makes it unsafe, even if the operator itself is small.
        from scrawler.formula import X_HEIGHT, LAYOUT_SCALE

        unit = X_HEIGHT / LAYOUT_SCALE
        rows = {"3D": 0, "2192": 1, "21D2": 1, "2B": 2}
        if hasattr(self.motion, "spacing_rng"):
            rows.update(
                {"2212": 2, "3C": 0, "3E": 0, "2265": 0, "2264": 0, "2260": 0, "2F": 2}
            )
        boxes = [g["bbox"] for g in glyphs]
        for g in glyphs:
            if g["c"] not in rows or (
                hasattr(self.motion, "spacing_rng")
                and any(role != "base" for _, _, role in g.get("groups", ()))
            ):
                continue
            b = g["bbox"]
            if g["c"] != "2F" and b[2] - b[0] < 1.15 * unit:
                continue
            gaps = (
                self.math_spacing[rows[g["c"]]]
                if self.math_spacing
                else (
                    (0.47, 0.64, 0.96, 1.30, 1.65)
                    if rows[g["c"]] != 2
                    else (0.44, 0.59, 0.79, 1.04, 1.24)
                )
            )
            for side in (0, 2):
                cut = b[side]
                if any(x0 < cut < x1 for x0, _, x1, _ in boxes):
                    continue
                left = [a[2] for a in boxes if a[2] <= cut]
                right = [a for a in boxes if a[0] >= cut]
                if not left or not right:
                    continue
                gap = min(a[0] for a in right) - max(left)
                target = (
                    np.interp(rng.random(), [0.1, 0.25, 0.5, 0.75, 0.9], gaps) * unit
                )
                # Spacing was measured between ink edges. Layout boxes include
                # bearings; reserve the smaller allowance for full-width arrows.
                bearing = (0.40, 0.26, 0.41)[rows[g["c"]]] * unit
                # The glyph writer can widen tall parentheses. In y'(0)=...
                # their centres lie above the equals sign, so its same-line
                # collision check can miss the right edge of the closing arc.
                floor = 0.13
                if self.derivatives or hasattr(self.motion, "spacing_rng"):
                    neighbour = max(left) if side == 0 else min(a[0] for a in right)
                    if any(
                        other["c"] in {"28", "29", "5B", "5D"}
                        and other["bbox"][2 - side] == neighbour
                        for other in glyphs
                    ):
                        floor = 0.70 if hasattr(self.motion, "spacing_rng") else 0.58
                desired = max(floor * unit, target - bearing)
                if g["c"] == "2F":
                    # Slash strokes sit outside the learned collision pass.
                    desired = max(gap, unit * rng.uniform(0.60, 0.76))
                limit = 0.76 if g["c"] == "2F" else 0.43
                shift = float(np.clip(desired - gap, -0.42 * unit, limit * unit))
                for a in right:
                    a[0] += shift
                    a[2] += shift

        if hasattr(self.motion, "spacing_rng"):
            self._separate_brackets(glyphs, unit, rng)

    @staticmethod
    def _separate_brackets(glyphs, unit, rng):
        # A cut that bisects another glyph (including a fraction bar) is unsafe.
        for g in glyphs:
            if g["c"] != "29" or any(
                role != "base" for _, _, role in g.get("groups", ())
            ):
                continue
            cut = g["bbox"][2]
            if any(a["bbox"][0] < cut < a["bbox"][2] for a in glyphs):
                continue
            right = [a for a in glyphs if a["bbox"][0] >= cut and a is not g]
            if not right:
                continue
            first = min(right, key=lambda a: a["bbox"][0])
            if first["c"] != "28" or first.get("groups") != g.get("groups"):
                continue
            gap = first["bbox"][0] - cut
            shift = max(0.0, unit * rng.uniform(0.31, 0.51) - gap)
            for a in right:
                a["bbox"][0] += shift
                a["bbox"][2] += shift

    def _function_marks(self, glyphs, rng):
        """Group upright identifiers only, within the original MathJax boxes."""
        from scrawler.formula import LAYOUT_SCALE

        keep, marks = [], []
        run = ""
        group = []

        def finish():
            if run not in self.math_functions:
                keep.extend(group)
                return
            lines = self._next_form(run, self.math_functions[run], rng)
            boxes = np.asarray([g["bbox"] for g in group]) * LAYOUT_SCALE
            left, top = boxes[:, :2].min(axis=0)
            right, bottom = boxes[:, 2:].max(axis=0)
            # Apply one small slant to the complete movement, including the dot.
            q = np.vstack(lines)
            q[:, 0] += rng.uniform(-0.035, 0.035) * q[:, 1]
            q -= q.min(axis=0)
            w, h = q.max(axis=0)
            width = (right - left) * rng.uniform(0.84, 0.94)
            height = bottom - top
            scale = min(width / w, height / h)
            q *= scale
            q += [(left + right - scale * w) / 2, bottom - scale * h]
            for path in np.split(q, np.cumsum(list(map(len, lines)))[:-1]):
                marks.append([[float(x), float(y), 0.5] for x, y in path])

        for g in glyphs:
            code = g["c"]
            if (
                g.get("node") != "mi"
                or len(code) != 2
                or not 97 <= int(code, 16) <= 122
            ):
                finish()
                group, run = [], ""
                keep.append(g)
                continue
            if group:
                _, t, r, b = group[-1]["bbox"]
                x, y, _, bottom = g["bbox"]
                unit = min(b - t, bottom - y)
                if abs(bottom - b) > 0.12 * unit or not 0 <= x - r <= 0.65 * unit:
                    finish()
                    group, run = [], ""
            group.append(g)
            run += chr(int(code, 16))
        finish()
        return keep, marks

    @staticmethod
    def _prime_clearance(glyphs):
        # A subscript can follow the primes in MathJax's traversal. Measure
        # the nearest bracket geometrically, before extracting any pen marks.
        boxes = [g["bbox"] for g in glyphs]
        for g in glyphs:
            if g["c"] != "2032":
                continue
            _, top, right, bottom = g["bbox"]
            gap = 0.87 * (bottom - top)
            for other in glyphs:
                if other["c"] not in {"28", "29", "5B", "5D"}:
                    continue
                cut, y, _, b = other["bbox"]
                if not (0 <= cut - right < gap and y < bottom and b > top):
                    continue
                if any(x < cut < r for x, _, r, _ in boxes):
                    continue
                shift = right + gap - cut
                for box in boxes:
                    if box[0] >= cut:
                        box[0] += shift
                        box[2] += shift
                break

    def _prime_marks(self, glyphs, rng):
        """One paired gesture per derivative. Keep each tick inside its script slot."""
        from scrawler.formula import LAYOUT_SCALE

        keep, marks = [], []
        i = 0
        while i < len(glyphs):
            first = glyphs[i]
            i += 1
            if first["c"] != "2032":
                keep.append(first)
                continue
            group = [first]
            while i < len(glyphs) and glyphs[i]["c"] == "2032":
                _, t, r, b = group[-1]["bbox"]
                left, top, _, bottom = glyphs[i]["bbox"]
                if max(abs(left - r), abs(top - t), abs(bottom - b)) > 0.4 * (b - t):
                    break
                group.append(glyphs[i])
                i += 1
            forms = self.derivatives.get(len(group))
            if not forms:
                keep.extend(group)
                continue
            form = self._next_form(("prime", len(group)), forms, rng)
            stretch = rng.uniform(0.96, 1.04)
            for glyph, path in zip(group, form, strict=True):
                lft, top, right, bottom = np.asarray(glyph["bbox"]) * LAYOUT_SCALE
                w, h = right - lft, bottom - top
                p = np.asarray(path)
                span = np.ptp(p, axis=0)
                p = p - (p.max(0) + p.min(0)) / 2
                p *= h * np.clip(1.2 * stretch, 0.52 / span[1], 0.98 / span[1])
                p[:, 0] *= min(1.0, 0.68 * w / max(np.ptp(p[:, 0]), 1e-8))
                p += [(lft + right) / 2, (top + bottom) / 2]
                marks.append([[float(x), float(y), 0.5] for x, y in p])
        return keep, marks

    def _pen_marks(self, glyphs, rng):
        from scrawler.formula import X_HEIGHT, LAYOUT_SCALE

        keep, marks = [], []
        for g in glyphs:
            c = g["c"]
            arrow = {"2192": "→", "21D2": "⇒"}.get(c)
            if arrow in self.math_variants:
                lines = self._next_form(arrow, self.math_variants[arrow], rng)
                p = np.vstack(lines)
                origin = p.min(axis=0)
                x, y, r, b = np.array(g["bbox"]) * LAYOUT_SCALE
                scale = np.array([r - x, b - y]) / np.ptp(p, axis=0)
                for line in lines:
                    points = (np.array(line) - origin) * scale + [x, y]
                    marks.append([[float(u), float(v), 0.5] for u, v in points])
            elif (
                c == "BAR"
                and (self.math_rules or hasattr(self.motion, "rule"))
                and g.get("node") not in ("msqrt", "mroot")
            ):
                x, y, r, b = np.array(g["bbox"]) * LAYOUT_SCALE
                rule = (
                    np.asarray(self._next_form(c, self.math_rules, rng))
                    if self.math_rules
                    else None
                )
                if hasattr(self.motion, "rule"):
                    marks.append(self.motion.rule(x, r, (y + b) / 2, X_HEIGHT, rule))
                    continue
                # Bound the whole curve, preserving its smoothness at the limit.
                amplitude = min(r - x, 0.075 * X_HEIGHT / max(abs(rule).max(), 1e-6))
                marks.append(
                    [
                        [float(u), float((y + b) / 2 + amplitude * v), 0.5]
                        for u, v in zip(np.linspace(x, r, len(rule)), rule)
                    ]
                )
            else:
                keep.append(g)
        return keep, marks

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
        # Scrawler concatenates k copies of the formula. Choose one trajectory
        # per position so its picker cannot collapse every x to the same form.
        n = len(classes) // k if k > 0 and len(classes) % k == 0 else len(classes)
        chosen = {
            i: self._next_form(c, self.math_variants[c], rng)
            for i, c in enumerate(classes[:n])
            if c in self.math_variants and c not in ignore
        }
        if self.motion:
            for i, c in enumerate(classes[:n]):
                if c in ignore:
                    continue
                controls = chosen.get(i, templates.get(c))
                if c == "P" and controls is None and "p" in self.math_variants:
                    # Use the writer's long-stem loop at the capital's cap height.
                    controls = self._next_form("p", self.math_variants["p"], rng)
                if controls is None:
                    continue
                varied = self.motion.form(c, controls)
                if varied is not controls:
                    chosen[i] = varied

        missing = [
            (i, c)
            for i, c in enumerate(classes)
            if c not in templates and c not in ignore and i % n not in chosen
        ]
        result = [
            variant(
                chosen[i % n] if i % n in chosen else templates[c],
                rng,
                0
                if self.monoline or i % n in chosen
                else 0.012
                if c in self.curves
                else 0.019,
            )
            if c in templates or i % n in chosen
            else {"strokes": []}
            for i, c in enumerate(classes)
        ]
        if missing:
            samples = super()._variants([c for _, c in missing], rng, k)
            for (i, _), sample in zip(missing, samples, strict=True):
                result[i] = sample
        return result

    def _differential_spaces(self, glyphs):
        from scrawler.formula import LAYOUT_SCALE, X_HEIGHT

        for left, right in zip(glyphs, glyphs[1:]):
            if left["c"] not in {"64", "1D451"} or right["c"] not in {
                "78",
                "79",
                "1D465",
                "1D466",
            }:
                continue
            cut = left["bbox"][2]
            if right["bbox"][0] < cut or left.get("groups") != right.get("groups"):
                continue
            # Never split a fraction, radical or overlay.
            if any(g["bbox"][0] < cut < g["bbox"][2] for g in glyphs):
                continue
            room = (0.69 if self.motion.georg else 0.34) * X_HEIGHT / LAYOUT_SCALE
            dx = max(0, cut + room - right["bbox"][0])
            for g in glyphs:
                if g["bbox"][0] >= cut:
                    g["bbox"][0] += dx
                    g["bbox"][2] += dx

    def _gesture_marks(self, glyphs):
        from scrawler.formula import LAYOUT_SCALE, X_HEIGHT

        keep, marks = [], []
        i = 0
        while i < len(glyphs):
            g = glyphs[i]
            i += 1
            if g["c"] == "221A" and i < len(glyphs):
                bar = glyphs[i]
                if bar["c"] == "BAR" and bar.get("node") in ("mroot", "msqrt"):
                    # A second bar above can be an enclosing root or a
                    # fraction rule. Reserve a gap even if both bars bend.
                    left, top, right, _ = bar["bbox"]
                    clearance = min(
                        (
                            (top - b) * LAYOUT_SCALE
                            for other in glyphs
                            if other["c"] == "BAR"
                            for x, _, r, b in [other["bbox"]]
                            if x < right and r > left and b < top
                        ),
                        default=float("inf"),
                    )
                    marks.append(
                        self.motion.root(
                            np.asarray(g["bbox"]) * LAYOUT_SCALE,
                            bar["bbox"][2] * LAYOUT_SCALE,
                            X_HEIGHT,
                            bar["node"] == "mroot",
                            rise_limit=clearance - 0.38 * X_HEIGHT,
                        )
                    )
                    i += 1
                    continue
            c = class_of(g["c"]) if g["c"] not in ("BAR", "TEXT") else None
            if c in DOTS and c != ":":
                marks.extend(
                    self.motion.dots(
                        np.asarray(g["bbox"]) * LAYOUT_SCALE,
                        X_HEIGHT,
                        1 if c in ("⋅", "·", ".") else 3,
                        c == ".",
                    )
                )
            else:
                keep.append(g)
        return keep, marks

    def _own_marks(self, glyphs, rng):
        # NFKC maps blackboard bold to ASCII. Preserve the double stroke
        # on number sets where a plain Z can be mistaken for the digit 2.
        from scrawler.formula import LAYOUT_SCALE

        if hasattr(self.motion, "spacing_rng"):
            self._operator_spaces(glyphs, self.motion.spacing_rng)
        elif self.math_spacing:
            self._operator_spaces(glyphs, rng)
        if self.derivatives:
            self._prime_clearance(glyphs)
        if self.math_functions:
            glyphs, functions = self._function_marks(glyphs, rng)
        else:
            functions = []
        if hasattr(self.motion, "root"):
            glyphs, gestures = self._gesture_marks(glyphs)
            functions.extend(gestures)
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
            if hasattr(self.motion, "division") and g["c"] in {"F7", "2F", "3A"}:
                from scrawler.formula import X_HEIGHT

                marks.extend(
                    self.motion.division(
                        g["c"], np.asarray(g["bbox"]) * LAYOUT_SCALE, X_HEIGHT
                    )
                )
                continue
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
        return other, extra + marks + functions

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
            if c == "∫" and self.compact_limits and c in self.curves:
                # The sampler can expand tall glyphs to 1.6 times their box
                # width. Leave room for both scripts without shifting them.
                b[2] -= 0.48 * (b[2] - b[0])
            elif c == "y":
                above = any(
                    left <= (b[0] + b[2]) / 2 <= r and 0 <= t - b[3] < height * 0.8
                    for left, t, r, _ in bars
                )
                if above:
                    b[1] -= height * 0.17
                    b[3] -= height * 0.17
                else:
                    b[3] += height * (0.04 if self.compact_limits else 0.37)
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
        if self.motion:
            self.motion.position(glyphs, class_of)
        marks = []
        if self.derivatives:
            glyphs, marks = self._prime_marks(glyphs, rng)
        if self.math_variants or self.math_rules or hasattr(self.motion, "rule"):
            glyphs, extra = self._pen_marks(glyphs, rng)
            marks.extend(extra)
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
            result = super()._compose_layout(glyphs, rng)
            if not marks:
                return result
            paths, missing = result
            return paths + marks, missing
        finally:
            self._integer = False
            self._loop_l = False

    def _script_factor(self, g):
        factor = super()._script_factor(g)
        return factor * g.get("digit_boost", 1.0) if factor < 1 else factor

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
