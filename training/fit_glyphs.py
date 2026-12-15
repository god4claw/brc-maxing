"""Fit smooth pen curves to isolated labelled grayscale glyphs on CPU."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch


def basis(count, rounds=2):
    rows = torch.eye(count)
    for _ in range(rounds):
        a, b = rows[:-1], rows[1:]
        rows = torch.cat(
            (
                rows[:1],
                torch.stack((0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b), 1).flatten(
                    0, 1
                ),
                rows[-1:],
            )
        )
    return rows


def fit(crop, strokes, steps=100):
    """Align a pen topology to ink by symmetric nearest-point loss and a smooth prior."""
    y, x = np.nonzero(crop < 170)
    if len(x) < 8:
        raise ValueError("Too little ink")
    ink = torch.tensor(np.column_stack([x, y]), dtype=torch.float32)
    ink -= ink.amin(0)
    width, height = ink.amax(0)
    if height < 4 or width < 2:
        raise ValueError("Degenerate ink box")
    ink /= height
    initial = torch.tensor(np.concatenate(strokes), dtype=torch.float32)
    initial -= initial.amin(0)
    initial *= ink.amax(0) / initial.amax(0).clamp(min=1e-4)
    design = torch.block_diag(*(basis(len(line), 3) for line in strokes))
    curvature = torch.block_diag(
        *(torch.diff(torch.eye(len(line)), n=2, dim=0) for line in strokes)
    )
    delta = torch.nn.Parameter(torch.zeros_like(initial))
    optimizer = torch.optim.Adam([delta], lr=0.009)
    density = torch.tensor(255 - crop[y, x], dtype=torch.float32)
    density /= density.sum()
    for _ in range(steps):
        optimizer.zero_grad()
        centers = design @ (initial + delta)
        distances = torch.cdist(centers, ink).square()
        loss = distances.amin(1).mean() + (distances.amin(0) * density).sum()
        loss = loss + 0.018 * delta.square().mean()
        if curvature.numel():
            loss = loss + 0.014 * (curvature @ delta).square().mean()
        loss.backward()
        optimizer.step()
    knots = (initial + delta.detach()).numpy()
    return np.split(knots, np.cumsum(list(map(len, strokes)))[:-1])


def train(manifest, source, target):
    # Each source image stays local. Only fitted parameters are exported.
    state = torch.load(source, map_location="cpu", weights_only=True)
    records = json.loads(manifest.read_text(encoding="utf-8"))
    rows = [
        row
        for row in state.get("math", torch.empty(0, 4)).tolist()
        if chr(int(row[0])) not in records
    ]
    for char, record in records.items():
        samples = record.get("samples", [record])
        if not samples or len(char) != 1:
            raise ValueError(f"Bad glyph: {char}")
        fitted = []
        for sample in samples:
            page = cv2.imdecode(
                np.fromfile(manifest.parent / sample["image"], dtype=np.uint8), 0
            )
            left, t, r, b = sample["box"]
            if page is None or not (
                0 <= left < r <= page.shape[1] and 0 <= t < b <= page.shape[0]
            ):
                raise ValueError(f"Bad box for {char}")
            crop = page[t:b, left:r]
            if len(samples) > 1:
                # Reject isolated grid remnants on close-up, single-pen samples.
                _, labels, stats, _ = cv2.connectedComponentsWithStats(
                    (crop < 170).astype(np.uint8)
                )
                cutoff = max(3, (crop < 170).sum() * 0.045)
                crop = np.where(stats[labels, cv2.CC_STAT_AREA] >= cutoff, crop, 255)
            fitted.append(fit(crop, record["strokes"]))
        curves = [np.median(part, axis=0) for part in zip(*fitted, strict=True)]
        for curve in curves:
            rows.extend(
                [ord(char), int(i == 0), float(x), float(y)]
                for i, (x, y) in enumerate(curve)
            )
    state["math"] = torch.tensor(rows, dtype=torch.float32)
    if not torch.isfinite(state["math"]).all():
        raise ValueError("Non-finite glyph weights")
    torch.save(state, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.manifest, args.source, args.target)
