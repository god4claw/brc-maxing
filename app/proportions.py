"""Small, opt-in correction for a writer with a curated stroke alphabet."""

import re

import numpy as np


def features(text, xy):
    # A phrase also contains gaps. Never estimate letter width from these.
    if not re.fullmatch(r"[а-яёА-ЯЁ]{3,}", text):
        return None
    width, height = np.ptp(xy[:, :2], axis=0)
    if min(width, height) <= 1e-6:
        return None
    n = len(text)
    lower = set(text.lower())
    return np.array([
        1.0, np.log(max(.1, width / (height * n)) / .52),
        min(1., np.log(n / 6)), bool(lower.intersection("бвёйф")),
        bool(lower.intersection("друфцщз")), text[0].isupper(),
    ])


def adjust(text, paths, coefficients):
    if coefficients is None or not paths:
        return paths
    f = features(text, np.concatenate(paths))
    if f is None:
        return paths
    # One transform per word preserves its joins, pen lifts and every y coordinate.
    scale = np.exp(np.clip(f @ coefficients, np.log(.88), np.log(1.12)))
    return [path * [scale, 1.] for path in paths]
