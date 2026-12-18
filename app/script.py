"""Shape-constrained pen synthesis. One labelled path group per character."""

import numpy as np

from .legibility import defects


MARKS = {
    "№": [
        [(0, 0), (0.04, -1.62), (0.96, -0.02), (1, -1.61)],
        [
            (1.36, -0.87),
            (1.2, -1.3),
            (1.46, -1.5),
            (1.83, -1.3),
            (1.74, -0.86),
            (1.34, -0.88),
        ],
        [(1.24, -0.59), (1.84, -0.63)],
    ],
    "+": [[(0, -0.7), (1.3, -0.74)], [(0.61, -1.4), (0.7, 0)]],
    "=": [[(0, -0.91), (1.35, -0.96)], [(0.02, -0.35), (1.34, -0.4)]],
    "/": [[(0, 0.2), (0.84, -1.8)]],
    '"': [[(0, -1.8), (0.06, -1.35)], [(0.36, -1.8), (0.4, -1.35)]],
    "…": [[(0, 0), (0.04, 0.04)], [(0.51, 0), (0.55, 0.04)], [(1.04, 0), (1.08, 0.04)]],
    ".": [[(0, 0), (0.04, 0.04)]],
    ",": [[(0.12, -0.11), (0.10, 0.10), (-0.04, 0.36)]],
    ":": [[(0, -0.8), (0.04, -0.76)], [(0.05, -0.02), (0.10, 0.02)]],
    ";": [[(0, -0.8), (0.04, -0.76)], [(0.12, -0.11), (0.1, 0.1), (-0.04, 0.36)]],
    "-": [[(0, -0.47), (0.7, -0.52)]],
    "–": [[(0, -0.47), (1, -0.52)]],
    "—": [[(0, -0.47), (1.6, -0.52)]],
    "!": [[(0, -1.84), (0.08, -0.42)], [(0.09, -0.04), (0.13, 0)]],
    "?": [
        [(0, -1.5), (0.24, -1.83), (0.78, -1.84), (1, -1.43), (0.52, -1), (0.48, -0.4)],
        [(0.5, 0), (0.54, 0.04)],
    ],
    "(": [[(0.5, -1.93), (0.1, -1.58), (0, -0.72), (0.13, 0.01), (0.49, 0.39)]],
    ")": [[(0, -1.93), (0.39, -1.58), (0.46, -0.72), (0.33, 0.01), (0.04, 0.39)]],
    "«": [
        [(0.41, -0.94), (0, -0.45), (0.4, -0.01)],
        [(0.83, -0.96), (0.42, -0.45), (0.82, -0.03)],
    ],
    "»": [
        [(0, -0.94), (0.41, -0.45), (0, -0.01)],
        [(0.42, -0.96), (0.83, -0.45), (0.42, -0.03)],
    ],
}


def smooth(controls):
    """Corner-cutting without spline overshoot, followed by bounded pen steps."""
    p = controls
    for _ in range(2):
        a, b = p[:-1], p[1:]
        p = np.vstack(
            [
                p[:1],
                np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2),
                p[-1:],
            ]
        )
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if d.max() < 0.13:
        return p
    # Subdivide each straight section instead of changing the endpoints.
    n = np.maximum(1, np.ceil(d / 0.13).astype(int))
    ix = np.repeat(np.arange(len(n)), n)
    f = (np.arange(len(ix)) - np.repeat(n.cumsum() - n, n)) / n[ix]
    return np.vstack([p[ix] + (p[ix + 1] - p[ix]) * f[:, None], p[-1:]])


def glyph(
    curves,
    rng,
    tilt,
    pace,
    base,
    mode=None,
    *,
    variation=1.0,
    jitter=True,
    angular=False,
):
    # Deform in space. Coincident points on a loop should move together.
    w = pace * np.clip(rng.normal(1, 0.105 * variation), 0.79, 1.22)
    h = np.clip(rng.normal(1, 0.10 * variation), 0.79, 1.22)
    lean = tilt + rng.normal(0, 0.085 * variation)
    bend, roll = rng.normal(0, 0.055 * variation, 2)
    result = []
    strength = rng.uniform(-1.5, 1.5) if mode else 0
    for i, controls in enumerate(curves):
        a = np.array(controls, float)
        if mode:
            a += strength * np.asarray(mode[i])
        x, y = a.T.copy()
        a[:, 0] = w * x - lean * y + bend * (1 if jitter else 0.24) * np.sin(y * 2.7)
        a[:, 1] = h * y + base + roll * x
        if len(a) > 3:
            noise = rng.normal(0, 0.031 * variation, a.shape)
            if jitter:
                a += np.clip(noise, -0.07, 0.07)
        if angular and len(a) >= 3:
            delta = np.diff(a, axis=0)
            delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-7)
            corners = np.flatnonzero((delta[1:] * delta[:-1]).sum(1) < -0.48) + 1
            a = np.insert(a, corners, a[corners], axis=0)
        result.append(smooth(a))
    return result


def clearance(left, right):
    """Room at the same pen height, allowing overhangs above and below."""
    a = left[left[:, 0] > left[:, 0].max() - 0.28]
    b = right[right[:, 0] < right[:, 0].min() + 0.28]
    paired = np.abs(a[:, None, 1] - b[None, :, 1]) < 0.14
    if not paired.any():
        return 0.16
    inset = (a[:, 0].max() - a[:, 0])[:, None] + (b[:, 0] - b[:, 0].min())
    return min(0.16, float(inset[paired].min()))


class GeorgRhythm:
    """Vary the size and optical spacing of a short run of Cyrillic letters."""

    def __init__(self, rng):
        self.rng = rng
        self.width, self.height, self.space = rng.normal(size=3)

    def advance(self):
        # A local trend plus a letter-specific deviation. Width and tracking
        # are partly compensating so a broad loop need not push a word apart.
        dw, dh, ds = self.rng.normal(size=3)
        self.width = 0.46 * self.width + 0.89 * dw
        self.height = 0.29 * self.height + 0.957 * dh
        self.space = 0.59 * self.space + 0.81 * ds
        width = np.clip(0.976 + 0.156 * self.width, 0.72, 1.34)
        height = np.clip(0.979 + 0.182 * self.height, 0.73, 1.33)
        return width, height

    def gap(self, connect):
        spread = self.space - 0.30 * self.width
        if connect:
            return float(np.clip(0.048 + 0.057 * spread, 0.012, 0.185))
        return float(np.clip(0.117 + 0.076 * spread, 0.059, 0.32))


def soften(path):
    """Filter by distance travelled, including joins, without moving pen lifts."""
    if len(path) < 4:
        return path
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if t[-1] < 0.20:
        return path
    u = np.linspace(0, t[-1], int(np.ceil(t[-1] / 0.030)) + 1)
    p = np.column_stack([np.interp(u, t, col) for col in path.T])

    # Keep deliberate reversals. A real corner has two long, stable arms
    # and turns the same way when measured at two different scales.
    def turns(radius):
        pad = np.pad(p, ((radius, radius), (0, 0)), mode="edge")
        a = p - pad[: -2 * radius]
        b = pad[2 * radius :] - p
        return (a * b).sum(1) / np.maximum(
            1e-8, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        )

    v = turns(3)
    corners = (v < -0.42) & (turns(6) < -0.50)
    peaks = np.flatnonzero(corners & (v < np.roll(v, 1)) & (v <= np.roll(v, -1)))
    keep = [0]
    for i in peaks:
        if i - keep[-1] >= 4 and len(p) - 1 - i >= 4:
            keep.append(int(i))
    keep.append(len(p) - 1)
    # Odd reflection makes the two sides meet at the vertex without
    # dragging a corner or a pen lift towards its neighbours.
    weights = np.exp(-0.5 * (np.arange(-9, 10) * u[1] / 0.115) ** 2)
    weights /= weights.sum()
    result = p.copy()
    for lo, hi in zip(keep, keep[1:]):
        if hi - lo < 5:
            continue
        pad = np.pad(
            p[lo : hi + 1], ((9, 9), (0, 0)), mode="reflect", reflect_type="odd"
        )
        result[lo : hi + 1] = np.column_stack(
            [np.convolve(col, weights, "valid") for col in pad.T]
        )
    result[keep] = p[keep]
    # Give a vertex a small pen radius, never a large circular turn.
    result[1:-1] = 0.25 * result[:-2] + 0.5 * result[1:-1] + 0.25 * result[2:]
    return result


def flowing_bridge(left, end, right=None):
    """Cubic tangent to the exit stroke. Stop on the rim for a pen lift."""
    start = left[-1]
    chord = end - start
    size = np.linalg.norm(chord)
    if size < 1e-8:
        return np.stack([start, end])

    def tangent(v):
        direction = v / max(np.linalg.norm(v), 1e-8)
        return (
            direction
            * min(size * 0.39, 0.15)
            * np.clip(0.62 + direction @ chord / size, 0.12, 1.0)
        )

    a = tangent(start - left[-min(4, len(left))])
    b = tangent(right[min(3, len(right) - 1)] - end if right is not None else chord)
    t = np.linspace(0, 1, 13)[:, None]
    return (
        start + (3 * t**2 - 2 * t**3) * chord + 3 * t * (1 - t) * ((1 - t) * a - t * b)
    )


def link_letter(paths, letter, prev, c, x):
    """Continue into a low entry or touch a stem. Lift after a closed loop."""
    left = paths[-1]
    first = letter[0]
    start = left[-1]
    if prev in "орьб" and start[0] < x - 0.12:
        # Resume on a closed loop with a short upstroke into the next letter.
        rim = left[left[:, 1] > -0.75]
        if not len(rim):
            return 0
        start = rim[np.argmax(rim[:, 0] - 0.2 * np.abs(rim[:, 1] + 0.3))]
        dx, dy = first[0] - start
        if not 0.015 < dx < 0.52 or abs(dy) > 0.55 or c in "тсаод":
            return 0
        bridge = flowing_bridge(np.stack([start - [0.12, 0], start]), first[0], first)
        letter[0] = np.vstack([bridge[:-1], first])
        return 1
    if start[0] <= x - 0.47 or not -0.86 < start[1] < 0.32:
        return 0
    dx, dy = first[0] - start
    if (
        0 < dx < 0.52
        and -0.53 < dy < 0.20
        and c not in "отадс"
        and (prev != "т" or dy > -0.32)
    ):
        bridge = flowing_bridge(left, first[0], first)
        paths[-1] = np.vstack([left, bridge[1:-1], letter.pop(0)])
        return 1
    # Approach the stem of т below the crossbar.
    rim = letter[-1] if c == "т" else first
    dx, dy = (rim - start).T
    valid = (
        (dx > 0.006)
        & (dx < 0.76)
        & (dy > -0.58)
        & (dy < 0.26)
        & (rim[:, 1] < 0.09)
        & (rim[:, 1] > -0.81)
    )
    if not valid.any():
        return 0
    candidates = rim[valid]
    target = candidates[
        np.argmin(np.linalg.norm(candidates - start + [0, 0.14], axis=1))
    ]
    if target[0] >= rim[:, 0].min() + 0.29:
        return 0
    tail = flowing_bridge(left, target)
    paths[-1] = np.vstack([left, tail[1:]])
    return 1


def line(atlas, text, spacing, rng, variation, flow=False, *, georg=False, caps=None, motion=None):
    paths = []
    prose = []
    joins = 0
    x = 0.0
    prev = ""
    previous = None
    tilt, pace, level = 0.0, 1.0, 0.0
    rhythm = None
    for i, c in enumerate(text):
        if c.isspace():
            rhythm = None
            x += spacing * rng.uniform(0.75, 1.14)
            prev = ""
            continue
        if not prev:
            tilt = rng.normal(-0.035, 0.056)
            pace = rng.uniform(0.87, 1.08)
            level = rng.uniform(-0.09, 0.07)
        personal = georg and ("а" <= c.lower() <= "я" or c.lower() == "ё")
        if personal:
            if rhythm is None:
                rhythm = GeorgRhythm(rng)
            width, height = rhythm.advance()
            level = 0.84 * level + rng.normal(0, 0.041)
        else:
            rhythm = None
            level = 0.78 * level + rng.normal(0, 0.062)
        controls = atlas[c] if c in atlas else MARKS[c]
        mode = variation.get(c)
        if caps is not None and c == "Р":
            # The alternate bowls have different knot counts from the atlas.
            # They already carry their own variation.
            controls, mode = caps.capital(), None
        if motion is not None and c == "П" and georg:
            controls, mode = motion.pe(i), None
        if personal and hasattr(motion, "controls"):
            controls, mode = motion.controls(i, controls, mode)
        letter = glyph(
            controls,
            rng,
            tilt,
            pace * width if personal else pace,
            level,
            mode,
            variation=0.46 if personal else 1.0,
            jitter=not personal,
            angular=personal and c in "мМтТлЛ",
        )
        if personal:
            for stroke in letter:
                y = stroke[:, 1] - level
                # Vary the body more than tall loops and descenders.
                stroke[:, 1] += (height - 1) * 1.35 * np.tanh(y / 1.25)
                if c in "дурф":
                    lift = 0.15 if c in "ду" else 0.13
                    stroke[:, 1] -= lift * np.logaddexp(0, 7 * y) / 7
        if personal and c == "м":
            # Broad diagonal upstrokes and shorter shoulders on lowercase м.
            for stroke in letter:
                stroke[:, 1] = level + (stroke[:, 1] - level) * 0.79
                stroke[:, 0] += 0.14 * (level - stroke[:, 1])
            if flow and prev and prev in "ие" and len(letter[0]) >= 3:
                stem = letter[0]
                letter[0] = stem[np.argmax(stem[: len(stem) // 3, 1]) :]
        if personal and c in "Тт":
            stem = letter[-1]
            if c == "т" and len(letter) == 2:
                # The short initial flick may point down. Keep the crossbar
                # shallow and seat the stem on it even for a narrow glyph.
                bar = letter[0]
                anchor = np.argmin(np.abs(bar[:, 0] - stem[0, 0]))
                center = bar[anchor, 1]
                width = np.ptp(bar[:, 0])
                scale = min(1.0, 0.39 * width / max(np.ptp(bar[:, 1]), 1e-6))
                bar[:, 1] = center + scale * (bar[:, 1] - center)
                stem[0] = bar[anchor]
            f = np.linspace(0, 1, len(stem))[:, None]
            stem[:] = 0.22 * stem + 0.78 * ((1 - f) * stem[0] + f * stem[-1])
        if motion is not None:
            letter = motion.letter(letter, i, c)
        pts = np.concatenate(letter)
        gap = rng.uniform(0.06, 0.21) if prev else 0
        if c in MARKS or prev in MARKS:
            gap = 0.24 if prev else 0
        if prev and c.isdigit():
            gap = max(0.22, gap)
        # A low exit can run directly into the next stroke, never a dot,
        # descender, crossbar, lifted accent or start of another word.
        connect = (
            prev
            and prev in ("абвгдеиклмнпсучштС" if flow else "аевиклмнпсучшюС")
            and c in ("абвгдезиклмнопрстуфхчшыьэя" if flow else "аебвдиолмпсучш")
            and (flow or len(letter) == 1)
            and len(paths[-1]) >= 6
            and rng.random() < (0.90 if flow else 0.78)
        )
        if (
            personal
            and prev
            and prev in "обырьяз"
            and c in "авгдезиклмнопрстуфхчшыьэя"
            and flow
        ):
            connect = True
        if connect:
            gap = rng.uniform(-0.025, 0.08)
        if flow and prev.islower() and c.islower():
            if rhythm is not None:
                gap = rhythm.gap(connect)
            else:
                gap = rng.uniform(0.015, 0.065) if connect else rng.uniform(0.072, 0.14)
            gap -= clearance(previous, pts)
        offset = x - pts[:, 0].min() + gap
        for p in letter:
            p[:, 0] += offset
        previous = pts
        if connect and personal and flow:
            joins += link_letter(paths, letter, prev, c, x)
        elif connect:
            start, end = paths[-1][-1], letter[0][0]
            if -0.42 < start[1] < 0.31 and start[0] > x - 0.18:
                dx, dy = end - start
                if len(letter) == 1 and 0.025 < dx < 0.52 and -0.6 < dy < 0.14:
                    bridge = smooth(
                        np.stack(
                            [start, start + [0.35 * dx, 0], end - [0.24 * dx, 0], end]
                        )
                    )
                    paths[-1] = np.vstack([paths[-1], bridge[1:-1], letter.pop(0)])
                    joins += 1
                elif flow:
                    # Meet the first visible edge, not the far side of a loop.
                    rim = letter[0]
                    diff = rim - start
                    near = (
                        (diff[:, 0] > 0.015)
                        & (diff[:, 0] < 0.38)
                        & (diff[:, 1] > -0.5)
                        & (diff[:, 1] < 0.12)
                    )
                    if near.any():
                        candidates = rim[near]
                        target = candidates[
                            np.argmin(np.linalg.norm(candidates - start, axis=1))
                        ]
                        if target[0] < rim[:, 0].min() + 0.23:
                            mid = start + [0.54 * (target[0] - start[0]), 0]
                            tail = smooth(np.stack([start, mid, target]))
                            paths[-1] = np.vstack([paths[-1], tail[1:]])
                            joins += 1
                elif dx > 0.16:
                    # For a loop that starts on the right, carry the tail to
                    # its left rim, lift the nib, then begin the loop.
                    rim = letter[0]
                    target = rim[np.argmin(np.linalg.norm(rim - start, axis=1))]
                    dx, dy = target - start
                    if 0.03 < dx < 0.47 and -0.36 < dy < 0.16:
                        tail = smooth(np.stack([start, start + [0.45 * dx, 0], target]))
                        paths[-1] = np.vstack([paths[-1], tail[1:]])
                        joins += 1
        if personal:
            prose.extend(range(len(paths), len(paths) + len(letter)))
        paths.extend(letter)
        x += np.ptp(pts[:, 0]) + gap
        prev = c
    for i in prose:
        paths[i] = soften(paths[i])
    return paths, joins


def evaluate(paths, text):
    # The pen-up column is reconstructed from the paths that will be inked.
    points = np.concatenate(paths)
    if not np.isfinite(points).all():
        raise ValueError("Некорректная траектория буквы.")
    pen = np.zeros(len(points))
    pen[np.cumsum(list(map(len, paths))) - 1] = 1.0
    noise = defects(points, pen, text)
    return noise


def supported(atlas, text):
    return bool(text.strip()) and all(
        c.isspace() or c in atlas or c in MARKS for c in text
    )


def render(
    atlas, text, spacing, seed, attempts, variation=None, *, flow=False, georg=False, notebook_caps=False, motion=None
):
    if not supported(atlas, text):
        return None
    rng = np.random.default_rng(seed)
    caps = None
    if notebook_caps and "Р" in text:
        from .symbol_motion import SymbolMotion

        caps = SymbolMotion(seed, True)
    best = None
    for _ in range(attempts):
        paths, joins = line(
            atlas, text, spacing, rng, variation or {}, flow, georg=georg, caps=caps, motion=motion
        )
        score = evaluate(paths, text)
        if best is None or score < best[0]:
            best = (score, paths, joins)
        if score == 0:
            break
    return best
