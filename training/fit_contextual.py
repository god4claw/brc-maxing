"""Fit normalised control-point offsets, keeping source words and images local."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from training.fit_glyphs import basis
from training.fit_script import observations


def contexts(manifests, atlas):
    rows = defaultdict(list)
    for manifest in manifests:
        labels = json.loads(Path(manifest).read_text(encoding="utf-8"))
        points = iter(observations(Path(manifest)))
        for _, word, *_ in labels:
            for i, char in enumerate(word):
                _, q = next(points)
                if char not in atlas or not char.islower() or len(q) < 14:
                    continue
                prev = word[i - 1] if i else ""
                nxt = word[i + 1 : i + 2]
                key = [
                    int(not prev),
                    int(not nxt),
                    int(prev in "оеауы" and bool(prev)),
                    int(nxt in "лтмия" and bool(nxt)),
                ]
                rows[char].append((key, q[:: max(1, len(q) // 96)]))
    return rows


def fit_offsets(strokes, records, steps=80):
    """Separate size and registration from writer-specific modes of motion."""
    initial = torch.tensor(np.vstack(strokes), dtype=torch.float32)
    design = torch.block_diag(*(basis(len(line)) for line in strokes))
    bending = torch.block_diag(
        *(torch.diff(torch.eye(len(line)), dim=0) for line in strokes)
    )
    keys, ink = zip(*records)
    targets = torch.stack(
        [p[torch.linspace(0, len(p) - 1, 96).round().long()] for p in ink]
    )
    scale = torch.tensor(
        [1 / (initial[:, 0].max() - initial[:, 0].min()).clamp(min=0.1), 1.0]
    )
    origin = torch.tensor([initial[:, 0].min(), 0.0])
    delta = torch.nn.Parameter(torch.zeros((len(records), *initial.shape)))
    align = torch.nn.Parameter(torch.zeros(len(records), 1, 4))
    opt = torch.optim.Adam([delta, align], lr=0.045)
    for _ in range(steps):
        offset = 0.22 * delta.tanh()
        q = (design @ (initial + offset) - origin) * scale
        q = q * (1 + 0.18 * align[:, :, :2].tanh()) + 0.19 * align[:, :, 2:].tanh()
        dist = torch.cdist(q, targets).clamp(max=0.31).square()
        mismatch = dist.amin(2).mean(1) + dist.amin(1).mean(1)
        loss = (
            mismatch.mean()
            + 0.12 * offset.square().mean()
            + 0.17 * (bending @ offset).square().mean()
            + 0.001 * align.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    valid = mismatch.detach().numpy() < 0.045
    if valid.sum() < 4:
        return None
    data = offset.detach().numpy()[valid].reshape(valid.sum(), -1)
    data -= data.mean(0)
    x = np.asarray(keys, dtype=float)[valid]
    x -= x.mean(0)
    weights = np.linalg.solve(x.T @ x + 3 * np.eye(x.shape[1]), x.T @ data)
    residual = data - x @ weights
    _, sigma, v = np.linalg.svd(residual, full_matrices=False)
    modes = v[:4] * sigma[:4, None] / np.sqrt(len(data))
    return np.vstack([weights, modes]).reshape(-1, len(initial), 2).round(5).tolist()


def learn(manifests, atlas):
    result = {}
    for c, rows in contexts(manifests, atlas).items():
        if len(rows) >= 4:
            offsets = fit_offsets(atlas[c], rows)
            if offsets is not None:
                result[c] = offsets
    return result
