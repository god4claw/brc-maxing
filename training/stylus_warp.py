"""G24. Smooth word-level deformations with a tablet trajectory transformer."""

import numpy as np
import torch
from torch import nn

SIZES = {"small": (64, 2, 4), "large": (192, 5, 6)}
ARMS = ("small", "small_aug", "large", "large_aug")
SEEDS = (101, 791)
SAMPLES = 128


def normalized(x):
    low = x.amin(dim=-2, keepdim=True)
    high = x.amax(dim=-2, keepdim=True)
    return (x - (low + high) * 0.5) / (high - low)[..., 1:2].clamp_min(1.0e-6)


def deform(x, p):
    """Eight bounded smooth coefficients, applied identically at shared points."""
    a, b, c, d, e, f, g, h = p.clamp(-1, 1).unsqueeze(-1).unbind(1)
    u, v = x.unbind(2)
    width = (u.amax(1, keepdim=True) - u.amin(1, keepdim=True)).clamp_min(0.1)
    # Within [-.5,.5], each one-dimensional remapping has positive slope.
    # Compose with shears, so even the most extreme allowed field cannot fold.
    t = u / width
    xx = u * (1 + 0.19 * a) + width * (0.06 * c + 0.115 * d * t) * (1 - 4 * t * t)
    yy = v + (0.085 * e + 0.14 * f * v) * (1 - 4 * v * v)
    xx = xx - 0.24 * b * yy
    z = xx / width.clamp_min(0.75)
    yy = yy + 0.09 * g * z + 0.05 * h * (1 - 4 * z * z)
    return torch.stack([xx, yy], dim=-1)


def pack_path(q):
    """Thin to a fixed number of observations. Mark any skipped lift."""
    if len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("Invalid input trace")
    xy = np.cumsum(q[:, :2], axis=0, dtype=float)
    if np.ptp(xy[:, 1]) < 1e-6:
        raise ValueError("Zero height")
    indices = np.rint(np.linspace(0, len(q) - 1, SAMPLES)).astype(int)
    # Retain exact extrema in the sampled grid when possible.
    for j in np.r_[xy.argmin(0), xy.argmax(0)]:
        indices[np.argmin(abs(indices - j))] = j
    indices.sort()
    lifts = np.r_[0, np.cumsum(q[:-1, 2] > 0.5)][indices]
    return np.c_[xy[indices], np.r_[np.diff(lifts) > 0, True]].astype("f")


def encode_text(word):
    if not (
        3 <= len(word) <= 10 and word.isascii() and word.isalpha() and word.islower()
    ):
        raise ValueError("Expected a lowercase English word of length 3 to 10")
    return [ord(c) - 96 for c in word] + [0] * (10 - len(word))


def tokens(xy, lifts):
    width = xy[:, :, 0].amax(1) - xy[:, :, 0].amin(1)
    narrow = xy[:, :, 0] / width[:, None].clamp_min(0.1)
    steps = xy[:, 1:] - xy[:, :-1]
    direct = steps / steps.norm(dim=-1, keepdim=True).clamp_min(0.005)
    steps = torch.cat([direct, steps.clamp(-0.2, 0.2) * 5], 2) * (
        1 - lifts[:, :-1, None]
    )
    forward = nn.functional.pad(steps, (0, 0, 0, 1))
    backward = nn.functional.pad(steps, (0, 0, 1, 0))
    return torch.cat(
        [xy, narrow[:, :, None], lifts[:, :, None], forward, backward], dim=2
    )


class Warp(nn.Module):
    def __init__(self, size):
        super().__init__()
        dim, depth, heads = SIZES[size]
        self.path = nn.Linear(12, dim)
        self.letter = nn.Embedding(27, dim, padding_idx=0)
        self.style = nn.Linear(24, dim)
        self.position = nn.Parameter(torch.randn(1, SAMPLES // 2 + 11, dim) * 0.1)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                dim,
                heads,
                4 * dim,
                dropout=0.08,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            depth,
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 8)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, xy, lifts, letters, style):
        motion = tokens(xy, lifts)
        path = self.path((motion[:, ::2] + motion[:, 1::2]) * 0.5)
        inputs = torch.cat(
            [self.style(style)[:, None], self.letter(letters), path], dim=1
        )
        return self.head(self.layers(inputs + self.position)[:, 0]).float().tanh()


def apply(q, params):
    xy = torch.from_numpy(q[:, :2].cumsum(axis=0, dtype=np.float64))[None]
    h = xy[0, :, 1].max() - xy[0, :, 1].min()
    if h < 1e-6 or not torch.isfinite(xy).all():
        raise ValueError("Bad trace")
    p = torch.as_tensor(params, dtype=xy.dtype).reshape(1, 8)
    if not torch.isfinite(p).all():
        raise ValueError("Bad displacement")
    result = q.copy()
    result[1:, :2] = (deform(normalized(xy), p)[0].diff(dim=0) * h).numpy()
    return result
