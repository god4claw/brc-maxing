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


def glyph(curves, rng, tilt, pace, base, mode=None, *, variation=1.0, jitter=True):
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
        a[:, 0] = w * x - lean * y + bend * np.sin(y * 2.7)
        a[:, 1] = h * y + base + roll * x
        if len(a) > 3:
            noise = rng.normal(0, 0.031 * variation, a.shape)
            if jitter:
                a += np.clip(noise, -0.07, 0.07)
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
    u = np.linspace(0, t[-1], int(np.ceil(t[-1] / 0.045)) + 1)
    p = np.column_stack([np.interp(u, t, col) for col in path.T])
    # Linear extrapolation preserves the tangent at each end. The short
    # symmetric kernel rounds small kinks without shifting a straight section.
    a = np.pad(p, ((3, 3), (0, 0)), mode="reflect", reflect_type="odd")
    weights = np.array([1, 6, 15, 20, 15, 6, 1]) / 64
    result = np.column_stack([np.convolve(col, weights, "valid") for col in a.T])
    result[[0, -1]] = path[[0, -1]]
    return result


def line(atlas, text, spacing, rng, variation, flow=False, *, georg=False):
    paths = []
    prose = []
    joins = 0
    x = 0.0
    prev = ""
    previous = None
    tilt, pace, level = 0.0, 1.0, 0.0
    rhythm = None
    for c in text:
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
        letter = glyph(
            atlas[c] if c in atlas else MARKS[c],
            rng,
            tilt,
            pace * width if personal else pace,
            level,
            variation.get(c),
            variation=0.46 if personal else 1.0,
            jitter=not personal,
        )
        if personal:
            for stroke in letter:
                y = stroke[:, 1] - level
                # Vary the body more than tall loops and descenders.
                stroke[:, 1] += (height - 1) * 1.35 * np.tanh(y / 1.25)
                if c in "ду":
                    stroke[:, 1] -= 0.15 * np.logaddexp(0, 7 * y) / 7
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
        if connect:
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
    atlas, text, spacing, seed, attempts, variation=None, *, flow=False, georg=False
):
    if not supported(atlas, text):
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(attempts):
        paths, joins = line(
            atlas, text, spacing, rng, variation or {}, flow, georg=georg
        )
        score = evaluate(paths, text)
        if best is None or score < best[0]:
            best = (score, paths, joins)
        if score == 0:
            break
    return best
