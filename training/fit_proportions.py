"""Robust log-width regression from paired reference and generated centre lines."""

import numpy as np

from app.proportions import features


def fit(rows):
    pairs = []
    for word, reference, generated in rows:
        x = features(word, generated)
        target = features(word, reference)
        if x is not None and target is not None:
            pairs.append((x, target[1] - x[1]))
    if len(pairs) < 12:
        raise ValueError("Для настройки ширины нужно хотя бы 12 отдельных слов.")
    x, y = map(np.asarray, zip(*pairs))
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Проверьте координаты штрихов.")
    # Ridge with Huber reweighting limits the effect of truncated scans.
    weights = np.ones(len(y))
    prior = np.diag([2., 4., 8., 6., 6., 6.])
    for _ in range(7):
        xt = x.T * weights
        beta = np.linalg.solve(xt @ x + prior, xt @ y)
        weights = .17 / np.maximum(np.abs(y - x @ beta), .17)
    return beta
