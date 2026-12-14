"""Train an unordered prompt bank for a frozen Scrawler denoiser from labelled traces."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from app import ink, nib, pen, transfer
from scrawler.text_model import _plan, ADVANCE, ALPHA_BAR, SCALE_X, SCALE_Y
from scrawler.common import DEVICE


def records(folder, split):
    notes = json.loads((folder / "lines.json").read_text(encoding="utf-8"))
    with np.load(folder / "lines.npz", allow_pickle=False) as data:
        return [
            (data[str(i)].astype("float32"), r["label"], r.get("nib"))
            for i, r in enumerate(notes)
            if r["split"] == split
        ]


def encode(model, refs):
    codes = [model.reference(q, s) for q, s in refs]
    profile = transfer.Profile(refs)

    def average(key):
        return F.normalize(
            sum(float(w) * c[key] for w, c in zip(profile.weights, codes)), dim=-1
        )

    # Discard ordering. Pool activation centroids, never the trajectories.
    keys = torch.cat([c["keys"][0, 1:] for c in codes])
    centers = keys[torch.randperm(len(keys))[:32]]
    for _ in range(16):
        groups = F.one_hot(torch.cdist(keys, centers).argmin(1), 32).float()
        centers = groups.T @ keys / groups.sum(0).clamp(min=1)[:, None]
    return dict(
        semb=average("semb"),
        embedding=average("embedding"),
        keys=centers[None],
        spread=torch.tensor(np.median([c["spread"] for c in codes])),
        target=torch.tensor(profile.target),
        orientation=torch.tensor(profile.orientation),
        spacing=torch.tensor(pen.spacing(refs) or 1.65),
        count=torch.tensor(len(refs)),
    )


def example(model, q, text, semb):
    if model.clean(text) != text:
        raise ValueError("Unsupported training characters")
    ids = [model.stoi[c] for c in text]
    # Allocate the observed number of pen samples across the planner's durations.
    prior = np.array(model._durations(text, semb), dtype=float)
    ends = np.rint(prior.cumsum() / prior.sum() * (len(q) - len(ids))).astype(int)
    durations = 1 + np.diff(np.r_[0, ends])
    plan = _plan(ids, durations)
    cond = {
        k: torch.tensor(
            v,
            device=DEVICE,
            dtype=torch.float32 if k in ("progress", "duration") else torch.long,
        )[None]
        for k, v in zip(("char", "prev", "next", "phase", "progress", "duration"), plan)
    }
    cond["mask"] = torch.ones(1, len(q), device=DEVICE)
    xy = np.cumsum(q[:, :2], axis=0)
    xy[:, 0] = (xy[:, 0] - ADVANCE * np.arange(len(q))) / SCALE_X
    xy[:, 1] = (xy[:, 1] - np.median(xy[:, 1])) / SCALE_Y
    x = torch.tensor(
        np.column_stack([xy, q[:, 2] * 2 - 1]), dtype=torch.float32, device=DEVICE
    )[None]
    return x, cond


def train(folder, dest, steps):
    torch.manual_seed(614)
    model = ink.pen_model()
    net = model.net.eval().requires_grad_(False)
    # cuDNN needs training buffers for the backward pass even with frozen weights.
    net.gru.train()
    net.gru.dropout = 0.0
    rows = records(folder, "fit")
    refs = [(q, s) for q, s, _ in rows]
    if len(refs) < 3:
        raise ValueError("Need at least three labelled lines")
    packed = encode(model, refs)
    packed["weight"] = torch.tensor(nib.weight(v for _, _, v in rows))
    items = [example(model, q, s, packed["semb"]) for q, s in refs]
    style = net.semb_proj(packed["semb"]) + net.src_emb[1:2]
    base = packed["keys"]
    delta = torch.nn.Parameter(torch.zeros_like(style))
    offset = torch.nn.Parameter(torch.zeros_like(base))
    opt = torch.optim.AdamW(
        [dict(params=[delta], lr=0.009), dict(params=[offset], lr=0.016)],
        weight_decay=0.01,
    )
    dest.mkdir(exist_ok=True, parents=True)

    def save(step):
        params = {**packed, "keys": base + offset, "delta": delta}
        torch.save(
            {k: v.detach().float().cpu() for k, v in params.items()},
            dest / f"style-{step}.pt",
        )

    def objective(i, seed):
        x, cond = items[i]
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        t = torch.randint(18, 94, (1,), device=DEVICE, generator=gen)
        noise = torch.randn(x.shape, device=DEVICE, generator=gen)
        a = ALPHA_BAR[t]
        z = a.sqrt() * x + (1 - a).sqrt() * noise
        keys = torch.cat([net.enc.sink[None], base + offset], 1)
        xy, lift = net(z, t, cond, style + delta, torch.zeros_like(x), keys)
        move = F.smooth_l1_loss(xy, x[:, :, :2])
        up = F.binary_cross_entropy_with_logits(lift, (x[:, :, 2] + 1) / 2)
        return (
            move
            + 0.06 * up
            + 0.012 * delta.square().mean()
            + 0.006 * offset.square().mean()
        )

    for step in range(steps + 1):
        if step in (0, steps // 2, steps):
            with torch.no_grad():
                loss = float(
                    torch.stack(
                        [objective(i, 501 + i) for i in range(len(items))]
                    ).mean()
                )
            print(
                step,
                "fit fixed noise loss",
                loss,
                "delta",
                float(delta.detach().norm()),
                "key update",
                float(offset.detach().norm()),
                flush=True,
            )
            save(step)
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = objective(step % len(items), step + 850)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([offset, delta], 0.1, error_if_nonfinite=True)
        opt.step()
    print(
        "peak MiB",
        torch.cuda.max_memory_allocated() // 2**20
        if torch.cuda.is_available()
        else "cpu",
    )


def export_adapter(base_path, tuned_path, output, strength=0.15, weight=0.63):
    """Shrink the learned update before distribution to preserve letter fidelity."""
    if not 0 <= strength <= 1 or not 0 < weight <= 2:
        raise ValueError("Invalid style strength or nib weight")
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    state = torch.load(tuned_path, map_location="cpu", weights_only=True)
    state["delta"] *= strength
    state["keys"] = base["keys"].lerp(state["keys"], strength)
    state["weight"] = torch.tensor(weight)
    torch.save(state, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--steps", type=int, default=144)
    p.add_argument("--strength", type=float, default=0.15)
    p.add_argument("--weight", type=float, default=0.63)
    a = p.parse_args()
    train(a.folder, a.dest, a.steps)
    export_adapter(
        a.dest / "style-0.pt",
        a.dest / f"style-{a.steps}.pt",
        a.dest / "adapter.pt",
        a.strength,
        a.weight,
    )
