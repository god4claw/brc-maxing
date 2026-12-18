"""Fit grid adapters from paired word envelopes and annotated grid measurements."""

import numpy as np
from app import ink_context


def fit_words(x, y, columns, penalty):
    """Robust multi-output ridge. Limit the influence of a bad segmentation."""
    design = x[:, :columns]
    coef = np.zeros(ink_context.SIZE)
    scale = np.array([0.22, 0.06, 0.06, 0.06, 0.11, 0.11, 0.11, 0.11])
    for _ in range(4):
        residual = y - x @ coef
        mass = np.minimum(1, scale / np.maximum(1e-5, abs(residual)))
        for j in range(len(scale)):
            w = design.T * mass[:, j]
            coef[:columns, j] = np.linalg.solve(
                w @ design + np.eye(columns) * penalty, w @ y[:, j]
            )
    return coef


def fit_rows(pages, prior_pitch):
    # Estimate trends *within* a sheet. A different margin or grid scale on a
    # lecture sheet should not become an effect of writing near the right edge.
    design = []
    pitch = []
    for page in pages:
        gaps = np.asarray(page["gaps"])
        if len(gaps) >= 3:
            center = gaps - gaps.mean(axis=0)
            design.append(center / np.sqrt(len(center)))
        if len(page["rows"]) >= 2:
            interval = np.diff(np.asarray(page["rows"])[:, 0])
            selected = interval[(interval >= 1.45) & (interval <= 3.6)]
            if len(selected):
                pitch.append(np.median(selected))
    z = np.vstack(design)
    x = z[:, :3]
    coef = np.linalg.solve(x.T @ x + np.eye(3) * len(design) * 0.035, x.T @ z[:, 3])
    return np.clip(coef[:2], -0.48, 0.48), float(
        np.clip(np.median(pitch), prior_pitch - 0.14, prior_pitch + 0.14)
    )
