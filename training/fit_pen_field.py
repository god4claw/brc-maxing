"""Fit Studio 2 displacements to pre-split (text, generated paths, target ink mask) triples.

Exclude held-out documents and words before calling fit. Keep multiple renders
of the same source together. All tensors are trained on the CPU.
"""

import numpy as np
import torch
from torch import nn

from app import pen_field as pf
from app.ink_context import resample


def normalized(points):
    span = np.ptp(points, 0)
    if span.min() < 1e-5 or not np.isfinite(points).all():
        raise ValueError("Invalid training geometry")
    return (points - points.min(0)) / span


def sample(points):
    return normalized(points)[np.linspace(0, len(points) - 1, 160).round().astype(int)]


def prepare(rows, writer):
    xs = []
    ys = []
    ratios = []
    features = []
    bases = []
    for word, paths, mask in rows:
        points = resample(paths)
        width, height = np.ptp(points, 0)
        x = sample(points)
        xs.append(x)
        ys.append(sample(np.argwhere(mask)[:, ::-1]))
        features.append(pf.inputs(paths, word))
        bases.append(pf.basis(x[:, 0]))
        ratios.append(height / width)
    if not xs:
        raise ValueError("Empty training set")
    x, y, f, sc, b = [
        torch.tensor(np.asarray(t), dtype=torch.float32)
        for t in (xs, ys, features, ratios, bases)
    ]
    # Retain the joint-model channel until export, then fold it into the bias.
    hint = torch.full_like(f[:, :, :1], 2 * writer - 1)
    return x, y, torch.cat([f, hint], 2), sc, b


def move(q, m, coef, ratio):
    dx, dy, z, bend, _ = torch.bmm(m, coef).unbind(-1)
    v = q[:, :, 1] - 0.5
    yy = q[:, :, 1] + 0.10 * dy + 0.22 * v * z + 0.085 * (1 - 4 * v * v) * bend
    xx = (
        q[:, :, 0]
        + 0.022 * dx
        + 0.15 * coef[:, :, 4].mean(1, keepdim=True) * (yy - 0.5) * ratio[:, None]
    )
    r = torch.stack((xx, yy), 2)
    r = r - r.amin(1, keepdim=True)
    return r / r.amax(1, keepdim=True)


def _train(data, writer, steps, seed):
    x, y, f, sc, b = data
    ids = np.arange(len(x))
    torch.manual_seed(seed)
    net0 = nn.Sequential(
        nn.Linear(pf.FEATURES + 1, 16), nn.Tanh(), nn.Linear(16, pf.OUTPUT), nn.Tanh()
    )
    opt = torch.optim.AdamW(net0.parameters(), lr=0.009)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.001)
    inp = f.clone()
    inp[:, :, 25:-1] = 0
    angle = torch.linspace(0, np.pi, 13)[:-1]
    proj = torch.stack((angle.cos() * 1.7, angle.sin()))
    targets = (y[ids] @ proj).sort(1).values
    for k in range(steps):
        sub = torch.randint(len(ids), (min(32, len(ids)),))
        j = ids[sub]
        co = net0(inp[sub])
        r = move(x[j], b[j], co, sc[j])
        cd = torch.cdist(r * r.new_tensor([2.0, 1.0]), y[j] * r.new_tensor([2.0, 1.0]))
        cd = 0.5 * (cd.amin(1).mean() + cd.amin(2).mean())
        sliced = ((r @ proj).sort(1).values - targets[sub]).abs().mean()
        loss = (
            cd
            + 0.45 * sliced
            + 0.004 * co.square().mean()
            + 0.006 * co.diff(dim=1).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    w, h, v, z = [p.detach().clone() for p in net0.parameters()]
    h += w[:, -1] * (2 * writer - 1)
    w = w[:, :-1].clone()
    w[:, 25:] = 0
    return w, h, v, z


def fit(rows, *, ensemble=False):
    """Return a weights-only pen_field entry for a profile with grid_context."""
    writer = 0 if ensemble else 1
    data = prepare(rows, writer)
    with torch.random.fork_rng(devices=[]):
        if ensemble:
            nets = [_train(data, writer, 110, seed) for seed in (11, 33, 55, 77)]
            w, h, v, z = zip(*nets)
            result = [
                torch.cat(w),
                torch.cat(h),
                torch.cat(v, 1) / len(nets),
                torch.stack(z).mean(0),
                torch.tensor(0.7),
            ]
        else:
            result = [*_train(data, writer, 210, 88), torch.tensor(1.0)]
    pf.unpack(result)
    return result
