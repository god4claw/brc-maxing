"""Smooth displacements shared by all strokes of a Cyrillic word."""

import numpy as np
from .ink_context import resample

KNOTS = 13
GROUPS = ("бвёйф", "друфцщз", "оаесэю", "жшщмты", "пникл", "гчхья")
FEATURES = 4 + 3 * 7 + 7 * 3
OUTPUT = 5


def inputs(paths, word):
    pts = np.concatenate(paths)
    start = pts.min(0)
    size = np.ptp(pts, 0)
    if min(size) < 1e-5:
        raise ValueError("Пустой контур.")
    samples = (resample(paths) - start) / size
    x, y = samples.T
    anchors = np.linspace(0, 1, KNOTS)
    n = len(word)
    global_x = [
        anchors * 2 - 1,
        np.full(KNOTS, np.log(n / 6)),
        np.full(KNOTS, float(word[0].isupper())),
        np.full(KNOTS, np.log(size[0] / size[1] / n * 2)),
    ]
    # Soft vertical ink histograms at this location and on either side.
    bins = np.linspace(0, 1, 7)
    basis = np.exp(-0.5 * ((y[:, None] - bins) / 0.123) ** 2)
    dx = (anchors[:, None] - x) * min(10, n)
    density = [
        np.exp(-0.5 * ((dx + offset) / 0.32) ** 2) @ basis * (min(10, n) / len(x))
        for offset in (-0.68, 0, 0.68)
    ]
    # Positional hints, not a hard uniform segmentation of the letters.
    cats = np.array(
        [[c in group for group in GROUPS] + [c.isupper()] for c in word.lower()], float
    )
    cats[0, -1] = word[0].isupper()
    progress = anchors[:, None] * n - np.arange(n) - 0.5
    letters = [
        np.exp(-0.5 * ((progress + offset) / 0.54) ** 2) @ cats for offset in (-1, 0, 1)
    ]
    return np.column_stack([*global_x, *density, *letters])


def basis(u):
    # Interpolate an open uniform cubic spline; clipping extends the end knots.
    a = np.clip(u, 0, 1) * (KNOTS - 1)
    i = np.floor(a).astype(int)
    t = a - i
    w = (
        np.stack(
            [
                (1 - t) ** 3,
                4 - 6 * t * t + 3 * t**3,
                1 + 3 * t + 3 * t * t - 3 * t**3,
                t**3,
            ],
            1,
        )
        / 6
    )
    m = np.zeros((len(a), KNOTS))
    for j in range(4):
        m[np.arange(len(a)), np.clip(i + j - 1, 0, KNOTS - 1)] += w[:, j]
    return m


def move(paths, field):
    points = np.concatenate(paths)
    origin = points.min(0)
    wh = np.ptp(points, 0)
    u, v = ((points - origin) / wh).T
    # Positive x derivative, then a small vertical quadratic and a global shear.
    # A single map for every stroke leaves touching ends coincident.
    dx, dy, scale, bend, _ = (basis(u) @ field).T
    q = v - 0.5
    y = v + 0.10 * dy + 0.22 * q * scale + 0.085 * (1 - 4 * q * q) * bend
    x = u + 0.022 * dx + 0.15 * field[:, 4].mean() * (y - 0.5) * wh[1] / wh[0]
    out = np.column_stack([x, y])
    out = (out - out.min(0)) / np.ptp(out, 0) * wh + origin
    return np.split(out, np.cumsum([len(p) for p in paths[:-1]]))


def unpack(bundle):
    import torch

    if bundle is None:
        return None
    if not isinstance(bundle, list) or len(bundle) != 5:
        raise ValueError("Повреждён профиль движения пера.")
    first = bundle[0]
    if (
        not isinstance(first, torch.Tensor)
        or first.ndim != 2
        or not 1 <= first.shape[0] <= 128
    ):
        raise ValueError("Неверный размер модели штрихов.")
    h = first.shape[0]
    for v, shape in zip(bundle, [(h, FEATURES), (h,), (OUTPUT, h), (OUTPUT,), ()]):
        if (
            not isinstance(v, torch.Tensor)
            or v.dtype != torch.float32
            or tuple(v.shape) != shape
            or v.layout != torch.strided
            or not torch.isfinite(v).all()
            or v.abs().max() > 12
        ):
            raise ValueError("Неверные веса модели штрихов.")
    if not 0 < float(bundle[-1]) <= 1:
        raise ValueError("Недопустимая сила коррекции.")
    return tuple(v.detach().numpy() for v in bundle)


def refine(paths, word, weights):
    import re
    from .script import evaluate

    if weights is None or not re.fullmatch("[А-Яа-яЁё]{3,18}", word):
        return paths
    if not paths or min(np.ptp(np.concatenate(paths), 0)) < 1e-5:
        return paths
    if not any(len(p) > 1 and np.any(np.diff(p, axis=0)) for p in paths):
        return paths
    w, b, v, h, strength = weights
    field = np.tanh(np.tanh(inputs(paths, word) @ w.T + b) @ v.T + h) * strength
    original = evaluate(paths, word)
    before = np.concatenate([np.diff(p, axis=0) for p in paths])
    lengths = np.linalg.norm(before, axis=1)
    # Back off on tight loops rather than creating a hook or a squeezed stem.
    for factor in (1.0, 0.5):
        proposed = move(paths, field * factor)
        after = np.concatenate([np.diff(p, axis=0) for p in proposed])
        stretch = np.linalg.norm(after, axis=1) / np.maximum(lengths, 1e-8)
        bad = (lengths > 1.0e-5) & ((stretch < 0.66) | (stretch > 1.48))
        if not bad.any() and evaluate(proposed, word) <= max(original, 0.25):
            return proposed
    return paths
