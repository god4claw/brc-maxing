"""Fit shared Cyrillic pen curves to ink from annotated words, without tracing stroke order.

Each manifest record is [path, word, baseline_y, body_height, x_boundaries].
Run from the repo root with python -m training.fit_script labels.json base.pt output.pt.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from training.fit_glyphs import basis
from training.script_prior import priors


def observations(manifest):
    for image, text, base, height, edges in json.loads(
        manifest.read_text(encoding="utf-8")
    ):
        if len(edges) != len(text) + 1 or min(np.diff(edges)) <= 0 or height <= 0:
            raise ValueError(f"Bad alignment: {text}")
        page = cv2.imdecode(np.fromfile(manifest.parent / image, dtype=np.uint8), 0)
        for char, left, right in zip(text, edges, edges[1:]):
            # Only include the band occupied by this letter, excluding nearby rows.
            top = max(
                0,
                round(
                    base
                    - height
                    * (
                        2.5
                        if char in "бв" or char.isupper() or char.isdigit()
                        else 1.33
                    )
                ),
            )
            bottom = round(base + height * (1.55 if char in "друфц" else 0.28))
            crop = page[top:bottom, left:right]
            y, x = np.nonzero(crop < 150)
            if len(x) < 8:
                raise ValueError(f"No ink for {char}")
            yield (
                char,
                torch.tensor(
                    np.column_stack([x / (right - left), (top + y - base) / height]),
                    dtype=torch.float32,
                ),
            )


def fit(paths, samples, steps):
    init = torch.tensor(np.concatenate(paths), dtype=torch.float32)
    design = torch.block_diag(*(basis(len(line), 2) for line in paths))
    # Normalise the horizontal axis only for matching. Preserve the bearing
    # and proportions of the pen path in the exported coordinate system.
    width = init[:, 0].max() - init[:, 0].min()
    transform = torch.tensor([1 / width, 1.0])
    origin = torch.tensor([init[:, 0].min(), 0.0])
    delta = torch.nn.Parameter(torch.zeros_like(init))
    local = torch.nn.Parameter(torch.zeros(len(samples), 4))
    # Per-instance shape deviations are centred to separate them from the
    # shared curve. Only the leading mode of variation is retained.
    variation = torch.nn.Parameter(torch.zeros((len(samples), *init.shape)))
    params = [delta, local, variation]
    opt = torch.optim.Adam(params, lr=0.022)
    max_size = max(map(len, samples))
    ink = torch.stack(
        [s[torch.linspace(0, len(s) - 1, max_size).round().long()] for s in samples]
    )
    for step in range(steps + 1):
        p = init + 0.15 * delta.tanh()
        individual = 0.145 * variation.tanh()
        individual = individual - individual.mean(0)
        q = (design @ (p + individual) - origin) * transform
        curve = (
            q * (1 + 0.16 * local[:, None, :2].tanh())
            + 0.18 * local[:, None, 2:].tanh()
        )
        dist = torch.cdist(curve, ink)
        mismatch = (
            dist.amin(2).clamp(max=0.38).square().mean()
            + dist.amin(1).clamp(max=0.38).square().mean()
        )
        if step == 0:
            first = float(mismatch.detach())
        if step == steps:
            break
        diff = p - init
        loss = (
            mismatch
            + 0.28 * diff.square().mean()
            + 0.19 * torch.diff(diff, dim=0).square().mean()
            + 0.002 * local.square().mean()
            + 0.145 * individual.square().mean()
            + 0.2 * torch.diff(individual, dim=1).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
    mode = torch.zeros_like(init)
    if len(samples) >= 3:
        _, scale, axes = torch.linalg.svd(
            individual.detach().flatten(1), full_matrices=False
        )
        mode = axes[0].reshape_as(init) * scale[0] / len(samples) ** 0.5
        mode = mode.clamp(-0.105, 0.105)
    return (
        mode.numpy(),
        np.split(p.detach().numpy(), np.cumsum(list(map(len, paths)))[:-1]),
        first,
        float(mismatch.detach()),
    )


def train(manifest, base, dest, steps=110):
    annotated = {}
    for ch, ink in observations(manifest):
        annotated.setdefault(ch, []).append(ink)
    atlas = priors()
    errors = []
    modes = {c: np.zeros_like(np.concatenate(val)) for c, val in atlas.items()}
    for ch, data in annotated.items():
        modes[ch], atlas[ch], start, end = fit(atlas[ch], data, steps)
        errors.append((start, end))
    rows = [
        [ord(c), int(i == 0), x, y]
        for c, paths in atlas.items()
        for path in paths
        for i, (x, y) in enumerate(path)
    ]
    state = torch.load(base, weights_only=True, map_location="cpu")
    # Share digit geometry with the mathematical compositor. Its coordinates
    # are normalised by glyph height rather than by lowercase height.
    if "math" in state:
        digits = {ch for ch in annotated if ch.isdigit()}
        kept = [r for r in state["math"].tolist() if chr(int(r[0])) not in digits]
        for ch in sorted(digits):
            pts = np.concatenate(atlas[ch])
            for line in atlas[ch]:
                normalized = (line - pts.min(0)) / np.ptp(pts[:, 1])
                kept.extend(
                    [ord(ch), int(i == 0), x, y] for i, (x, y) in enumerate(normalized)
                )
        state["math"] = torch.tensor(kept, dtype=torch.float32)
    state["script"] = torch.tensor(rows, dtype=torch.float32)
    state["variation"] = torch.tensor(
        np.concatenate(list(modes.values())), dtype=torch.float32
    )
    state["observed"] = torch.tensor(sorted(map(ord, annotated)), dtype=torch.int32)
    if not torch.isfinite(state["script"]).all():
        raise ValueError("Invalid fit")
    torch.save(state, dest)
    print(
        "characters",
        len(annotated),
        "samples",
        sum(map(len, annotated.values())),
        "fit objective",
        np.mean(errors, axis=0),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("manifest", "base", "dest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.manifest, args.base, args.dest)
