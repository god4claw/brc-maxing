"""Refine a notebook adapter on aligned word masks. All lengths are in grid cells."""

import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from app.styles import unpack
from training.fit_glyphs import basis


def observations(manifest):
    """Read fit_script rows extended with grid pitch in pixels and optional weight."""
    page = previous = None
    for image, text, base, height, edges, pitch, *options in json.loads(
        manifest.read_text(encoding="utf-8")
    ):
        weight = options[0] if options else 1.0
        if (
            len(options) > 1
            or not np.isfinite([weight, pitch, height]).all()
            or min(weight, pitch, height) <= 0
            or not text.isalpha()
            or not text.islower()
            or len(text) < 2
            or len(edges) != len(text) + 1
            or min(np.diff(edges)) <= 0
        ):
            raise ValueError(f"Bad word or alignment: {text}")
        if image != previous:
            page = cv2.imdecode(np.fromfile(manifest.parent / image, dtype=np.uint8), 0)
            previous = image
        if (
            page is None
            or edges[0] < 0
            or edges[-1] > page.shape[1]
            or not 0 <= base < page.shape[0]
        ):
            raise ValueError(f"Invalid page or bounds: {image}")
        parts = []
        for c, left, right in zip(text, edges, edges[1:]):
            top = max(0, round(base - height * (2.5 if c in "бвёй" else 1.33)))
            bottom = round(base + height * (1.55 if c in "друфцщз" else 0.28))
            pts = np.argwhere(page[top:bottom, left:right] < 128)[:, ::-1]
            if not len(pts):
                raise ValueError(f"No ink for {c} in {text} ({image})")
            parts.append(pts + [left - edges[0], top - base])
        yield (
            float(weight),
            text,
            np.concatenate(parts) / pitch,
            (np.array(edges) - edges[0]) / pitch,
            height / pitch,
        )


def train_words(raw, words, steps=180, blend=0.7):
    """Only share bounded changes to pen controls. Discard local alignment parameters."""
    if not words or steps < 1 or not 0 < blend <= 1:
        raise ValueError("Provide labelled words, positive steps and blend in (0, 1].")
    atlas = unpack(raw)
    ctrl = raw[:, 2:].detach().clone()
    alpha = sorted({c for _, w, *_ in words for c in w})
    key = {c: i for i, c in enumerate(alpha)}
    # Each sampled pen position is a fixed convex combination of control points.
    # Resampling by chord length keeps tight bends from dominating the objective.
    inds = []
    weights = []
    for c in alpha:
        if c not in atlas:
            raise ValueError(f"Missing letter: {c}")
        paths = atlas[c]
        idx = torch.where(raw[:, 0] == ord(c))[0]
        B = torch.block_diag(*(basis(len(line), 3) for line in paths))
        p = (B @ ctrl[idx]).numpy()
        dist = np.linalg.norm(np.diff(p, axis=0), axis=1)
        dist[np.cumsum([len(path) * 8 for path in paths])[:-1] - 1] = 0
        ts = np.r_[0, np.cumsum(dist)]
        j = np.searchsorted(ts, np.linspace(0, ts[-1], 26))
        j = np.minimum(j, len(ts) - 1)
        b = B[j]
        ib = b.argsort(1, descending=True)[:, :4]
        # Pad simple letters with zero coefficients to stack them with cursive ones.
        pad = (0, 4 - ib.shape[1])
        inds.append(torch.nn.functional.pad(idx[ib], pad))
        weights.append(torch.nn.functional.pad(b.gather(1, ib), pad))

    ids = torch.stack(inds)
    coeff = torch.stack(weights)[..., None]
    lens = [len(w) for n, w, *_ in words]
    L = max(lens)
    N = len(words)
    letter = torch.zeros((N, L), dtype=torch.long)
    valid = torch.arange(L)[None, :] < torch.tensor(lens)[:, None]
    targets = torch.zeros((N, 192, 2))
    edges = torch.zeros((N, L))
    ht = torch.zeros(N)
    for i, (n, w, p, e, h) in enumerate(words):
        letter[i, : len(w)] = torch.tensor([key[c] for c in w])
        targets[i] = torch.tensor(
            p[np.linspace(0, len(p) - 1, 192).round().astype(int)]
        )
        edges[i, : len(w)] = torch.tensor(e[:-1])
        ht[i] = h
    # Separate local letter pose and word pose from the shared control points.
    delta = torch.nn.Parameter(torch.zeros_like(ctrl))
    local = torch.nn.Parameter(torch.zeros(N, L, 5))
    pose = torch.nn.Parameter(torch.zeros(N, 4))
    params = [delta, local, pose]
    opt = torch.optim.Adam(
        [dict(params=[delta], lr=0.022), dict(params=[local, pose], lr=0.052)]
    )
    validpts = valid.repeat_interleave(26, dim=1)
    idx = torch.where(torch.diff(raw[:, 0]) == 0)[0]
    idx = idx[raw[idx + 1, 1] == 0]
    freq = collections.Counter("".join(w for n, w, *_ in words))
    factors = torch.tensor(
        [min(1, freq.get(chr(int(c)), 0) / 12) ** 0.5 for c in raw[:, 0]]
    )[:, None]
    samplewt = torch.tensor([float(weight) for weight, *_ in words])
    W = torch.tensor([row[3][-1] for row in words], dtype=torch.float32)[:, None]
    for step in range(steps + 1):
        offset = 0.20 * delta.tanh() * factors
        vecs = ctrl + offset
        seq = (vecs[ids] * coeff).sum(2)
        x = seq[:, :, 0]
        x0 = x.amin(1)
        width = x.amax(1) - x0
        x = (x - x0[:, None])[letter]
        y = seq[:, :, 1][letter]
        dx, dy, sx, sy, sl = (local.tanh()[..., None]).unbind(dim=2)
        scale, tilt, roll, shift = (pose.tanh()[:, :, None]).unbind(dim=1)
        strides = (width[letter] + 0.044) * (1 + 0.18 * sx.squeeze(2)) * valid
        start = strides.cumsum(1) - strides
        total = torch.sum(strides, dim=1, keepdim=True)
        x = (
            x * (1 + 0.18 * sx) - 0.12 * sl * (y + 0.5) + 0.19 * dx + start[..., None]
        ) * (W / total)[..., None]
        y = ((1 + 0.15 * sy) * y + 0.20 * dy) * ht[:, None, None]
        x = x - 0.16 * tilt[..., None] * y
        y = (
            y * (1 + 0.14 * scale[..., None])
            + 0.20 * shift[..., None]
            + 0.04 * roll[..., None] * (x - W[..., None] / 2)
        )
        pred = torch.stack([x, y], -1).flatten(1, 2)
        dist = torch.cdist(pred, targets)
        near_pred = (dist.amin(2).clamp(max=0.49).square() * validpts).sum(
            1
        ) / validpts.sum(1)
        near_true = (
            dist.masked_fill(~validpts[..., None], 10)
            .amin(1)
            .clamp(max=0.49)
            .square()
            .mean(1)
        )
        mismatch = ((near_pred + near_true) * samplewt).mean()
        starts = start * W / total
        anchor = (((starts - edges).clamp(-1, 1).square()) * valid).sum() / valid.sum()
        smoothness = (offset[idx] - offset[idx + 1]).square().mean()
        loss = (
            mismatch
            + 0.078 * smoothness
            + 0.12 * offset.square().mean()
            + 0.0025 * local.square().mean()
            + 0.0018 * pose.square().mean()
            + 0.034 * anchor
        )
        if step % 30 == 0 or step == steps:
            print(
                step,
                *(round(t.item(), 6) for t in (loss, mismatch, anchor, smoothness)),
                flush=True,
            )
        if step == steps:
            fitted = raw.clone()
            fitted[:, 2:].lerp_(vecs.detach(), blend)
            unpack(fitted)
            return fitted
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        if step == 100:
            for g in opt.param_groups:
                g["lr"] *= 0.45


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--blend", type=float, default=0.7)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new file for the candidate.")
    # Avoid parallel reductions changing the path of the optimizer.
    torch.set_num_threads(1)
    state = torch.load(args.adapter, map_location="cpu", weights_only=True)
    state["script"] = train_words(
        state["script"], list(observations(args.manifest)), args.steps, args.blend
    )
    with args.output.open("xb") as out:
        torch.save(state, out)


if __name__ == "__main__":
    main()
