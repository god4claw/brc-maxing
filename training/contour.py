"""Symmetric nearest-point distance in units of line height."""

import numpy as np
import torch


def outline(q):
    p = q[:, :2].cumsum(0)
    return torch.from_numpy(
        (p - (p.min(0) + p.max(0)) / 2) / max(1e-6, np.ptp(p[:, 1]))
    )


def distance(a, b):
    d = torch.cdist(outline(a), outline(b))
    return float((d.amin(0).mean() + d.amin(1).mean()) / 2)
