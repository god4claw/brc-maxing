"""Small conditional corrections for the ink envelope of a grid word."""

import re
import numpy as np


def envelope(points):
    lo = points.min(axis=0)
    width, height = np.ptp(points, axis=0)
    if min(width, height) < 1e-6:
        raise ValueError("Пустой контур слова.")
    u, v = ((points - lo) / [width, height]).T
    # Match the centre of mass along the pen line, independent of sample rate.
    cuts = np.quantile(u, [0.25, 0.5, 0.75])
    band = np.minimum((4 * u).astype(int), 3)
    avg = np.bincount(band, v, minlength=4)
    avg /= np.maximum(1, np.bincount(band, minlength=4))
    return np.r_[np.log(width / height), cuts, avg - avg.mean()]


def resample(paths):
    # Never integrate the fictitious segments between pen lifts.
    lines = []
    for path in paths:
        if len(path) < 2:
            continue
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if t[-1] > 0:
            s = np.arange(min(1500, max(2, round(t[-1] * 24)))) + 0.5
            s *= t[-1] / len(s)
            lines.append(np.column_stack([np.interp(s, t, a) for a in path.T]))
    return np.concatenate(lines)


def features(text, shape, across, down):
    word = text.lower()
    n = len(word)
    groups = ("бвёйф", "друфцщз", "шщмжыт", "оаесэю", "илинпк")
    v = [1.0, np.log(n / 6), text[0].isupper(), shape[0] - np.log(n / 2)]
    v.extend(float(any(c in group for c in word)) for group in groups)
    v.extend((shape[1:4] - [0.25, 0.5, 0.75]) * 8)
    v.extend(shape[4:] * 5)
    v.extend(np.clip([across, down], 0, 1) * 2 - 1)
    for part in (word[:2], word[2:-2], word[-2:]):
        v.extend(sum(c in group for c in part) / max(1, len(part)) for group in groups)
    return np.asarray(v)


SIZE = (33, 8)


def adjust(paths, token, across, down, weights, shear=0.0):
    if not re.fullmatch("[а-яА-ЯёЁ]{3,}", token):
        return paths
    points = np.concatenate(paths)
    width, height = np.ptp(points, axis=0)
    if min(width, height) < 1e-5:
        return paths
    if not any(len(p) > 1 and np.any(np.diff(p, axis=0)) for p in paths):
        return paths
    shape = envelope(resample(paths))
    delta = features(token, shape, across, down) @ weights
    stretch = np.exp(np.clip(delta[0], -0.145, 0.145))
    # Piecewise cubic displacements have zero derivative at every knot.
    # Bounded displacements keep x monotone and preserve crossings and joins.
    dx = np.r_[0.0, np.clip(delta[1:4], -0.029, 0.029), 0.0]
    dy = np.clip(delta[4:], -0.055, 0.055)
    origin = points[:, 0].min()
    u = np.clip((points[:, 0] - origin) / width, 0, 1)

    def smooth(knots, s):
        s = np.clip(s, 0, len(knots) - 1)
        j = np.minimum(s.astype(int), len(knots) - 2)
        t = s - j
        return knots[j] + (knots[j + 1] - knots[j]) * t * t * (3 - 2 * t)

    points[:, 0] = origin + width * stretch * (u + smooth(dx, 4 * u))
    points[:, 1] += height * smooth(dy, 4 * u - 0.5)
    points[:, 0] += shear * points[:, 1]
    return np.split(points, np.cumsum([len(p) for p in paths[:-1]]))
