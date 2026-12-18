"""Writer-specific placement in MathJax units and in pen x-heights."""

import numpy as np

DIGITS = {f"{i:X}" for i in range(48, 58)}
STACKED = {"2211", "220F", "22C3", "22C2", "22C0", "22C1", "222B", "222E"}


def _bounds(group):
    boxes = [g["bbox"] for g in group]
    return tuple(op(b[i] for b in boxes) for i, op in enumerate((min, min, max, max)))


def _move(group, glyphs, dx, dy):
    # Keep every gap that separates two boxes on their only separating
    # axis. Preserve a little white space for the downstream pen sampler.
    members = {id(g) for g in group}
    others = [g for g in glyphs if id(g) not in members]
    for g in group:
        x, y, r, b = g["bbox"]
        for other in others:
            l, t, u, v = other["bbox"]
            if min(b, v) > max(y, t):
                if u <= x:
                    dx = max(dx, min(0, u + 55 - x))
                elif r <= l:
                    dx = min(dx, max(0, l - 55 - r))
    # Resolve vertical clearance only after the whole group's x is fixed.
    for g in group:
        x, y, r, b = g["bbox"]
        for other in others:
            l, t, u, v = other["bbox"]
            if min(r + dx, u) > max(x + dx, l):
                pad = 110 if other["c"] == "BAR" else 60
                if v <= y:
                    dy = max(dy, min(0, v + pad - y))
                elif b <= t:
                    dy = min(dy, max(0, t - pad - b))
    for g in group:
        l, t, r, b = g["bbox"]
        g["bbox"] = [l + dx, t + dy, r + dx, b + dy]


class ScriptPlacement:
    """One draw per attachment. All terms of n+1 share the same offset."""

    def __init__(self, seed, georg):
        self.rng = np.random.default_rng([seed, 7061])
        self.georg = georg

    def apply(self, glyphs):
        groups = {}
        for g in glyphs:
            for depth, (start, tag, role) in enumerate(reversed(g.get("groups", ()))):
                group = groups.setdefault((depth, start, tag), {})
                group.setdefault(role, []).append(g)
        if not groups:
            from scrawler.formula import _fix_limits

            _fix_limits(glyphs)
            return
        for (depth, _, tag), group in sorted(groups.items()):
            base = group.get("base")
            if not base:
                continue
            code = base[-1]["c"]
            integral = code in {"222B", "222E"}
            stacked = tag in {"munder", "mover", "munderover"}
            if stacked and code not in STACKED:
                continue  # accents and decorated text
            left, top, right, bottom = base[-1]["bbox"]
            height = bottom - top
            shared = self.rng.uniform(-1, 1)
            for role in ("up", "down"):
                script = group.get(role)
                if not script or any(
                    g["c"] in {"2032", "2033", "2034"} for g in script
                ):
                    continue
                x, y, r, b = _bounds(script)
                up = role == "up"
                lateral, vertical, size = self.rng.uniform(-1, 1, 3)
                unit = min(1.0, (b - y) / 360) * (1 if self.georg else 0.79)
                dx = unit * (82 * lateral + 28 * shared)
                dy = unit * (122 * vertical + 38 * shared + (-12 if up else 52))
                if stacked:
                    dx *= 1.55
                elif integral and height > 0:
                    # Side limits follow the hook and foot. The Matvey pen
                    # narrows the integral to 52% of the original box later.
                    edge = right if self.georg else left + 0.52 * (right - left)
                    gap = (0.035 if self.georg else 0.058) if up else 0.066
                    dx = edge - x + height * (gap + 0.054 * lateral + 0.018 * shared)
                    if b - y < 0.4 * height:
                        if self.georg:
                            level = 0.03 if up else 1.10
                        else:
                            level = 0.05 if up else 0.96
                        dy = (
                            top
                            + height * (level + 0.065 * vertical + 0.018 * shared)
                            - (y + b) / 2
                        )
                elif code in DIGITS and script[0]["c"] in {"2212", "2B"}:
                    # Make the sign in 10^{-2} clear the top of the zero.
                    dx = max(dx, right + 110 - x)
                    if up:
                        dy = min(dy, -35)
                _move(script, glyphs, dx, dy)
                if depth == 0 and len(script) == 1 and script[0]["c"] in DIGITS:
                    # Undo part of the second shrink applied to small digits.
                    # Never enlarge a digit into a nearby fraction rule.
                    boost = 0.105
                    if integral and not stacked:
                        boost = (0.89 if up else 0.23) if self.georg else 0.72
                    x, y, r, b = script[0]["bbox"]
                    if not any(
                        g["c"] == "BAR"
                        and g["bbox"][0] < r + 140
                        and g["bbox"][2] > x - 60
                        for g in glyphs
                    ):
                        script[0]["digit_boost"] = 1 + boost + 0.09 * size


class LineMotion:
    """Smooth movement along a wrapped row, independent of stroke sampling."""

    def __init__(self, seed, georg):
        self.rng = np.random.default_rng([seed, 7062])
        self.georg = georg

    def apply(self, row, height):
        span = sum(w.width + w.gap for w in row)
        if len(row) < 2 or span * height < 7:
            return
        # Midline measurements are in cells. Short lines cover only part
        # of a gesture. Use the same tangent for an attached punctuation mark.
        amp = (0.17 if self.georg else 0.11) / height
        step = self.rng.uniform(6, 10) / height
        knots = np.clip(self.rng.normal(size=int(span / step) + 2), -1.6, 1.6) * amp
        trend = self.rng.uniform(-1, 1) * (0.015 if self.georg else 0.006)
        x = -span / 2
        for i, word in enumerate(row):
            x += word.gap
            mid = x + word.width / 2
            if i == 0 or word.gap > 0.19:
                i0, t = divmod((mid + span / 2) / step, 1.0)
                a, b = knots[int(i0) : int(i0) + 2]
                dy = a + (b - a) * t * t * (3 - 2 * t) + trend * mid
                slope = (
                    0
                    if word.math
                    else np.clip(
                        (b - a) * 6 * t * (1 - t) / step + trend, -0.033, 0.033
                    )
                )
                anchor = mid
            for path in word.paths:
                path[:, 1] += dy + slope * (x + path[:, 0] - anchor)
            x += word.width
