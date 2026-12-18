"""Fit isolated continuous tablet prompts against a frozen denoiser, with a wall-time budget."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from app import ink
from training.fit_lora import frozen_backbone, validate
from training.fit_style import example
from scrawler.common import DEVICE
from scrawler.text_model import ALPHA_BAR

STEPS = (64, 256, 768, 1536)


def error(x, xy, lift, mask):
    """Average within each word before summing over independent profiles."""
    target = x[:, :, :2]
    move = F.smooth_l1_loss(xy, target, reduction="none").mean(-1)
    up = F.binary_cross_entropy_with_logits(
        lift, (x[:, :, 2] + 1) / 2, reduction="none"
    )
    down = (x[:, :-1, 2] < 0) * mask[:, 1:] * mask[:, :-1]
    velocity = F.smooth_l1_loss(
        xy.diff(dim=1), target.diff(dim=1), reduction="none"
    ).mean(-1)
    return ((move + 0.06 * up) * mask).sum(1) / mask.sum(1).clamp(min=1) + 0.15 * (
        velocity * down
    ).sum(1) / down.sum(1).clamp(min=1)


def pack(items):
    def pad(values):
        return pad_sequence([v.squeeze(0) for v in values], batch_first=True)

    return pad([x for x, c in items]), {
        k: pad([c[k] for x, c in items]) for k in items[0][1]
    }


def clip_rows(params, limit=0.1):
    # No reduction across authors. A noisy writer cannot shrink another's update.
    norm = (
        torch.stack([p.grad.flatten(1).square().sum(1) for p in params]).sum(0).sqrt()
    )
    scale = (limit / norm.clamp(min=1.0e-8)).clamp(max=1.0)
    for p in params:
        p.grad.mul_(scale.reshape(-1, *([1] * (p.ndim - 1))))


@torch.no_grad()
def load(root, ids, model):
    states = []
    examples = []
    for i in ids:
        base = torch.load(
            root / "refs" / f"{i}.pt", map_location="cpu", weights_only=True
        )
        states.append(base)
        with np.load(root / "refs" / f"{i}.npz") as data:
            rows = [
                (data[f"r{j}"], w, None) for j, w in enumerate(data["words"].tolist())
            ]
        if len(rows) != int(base["count"]) or not 4 <= len(rows) <= 1000:
            raise ValueError("Unexpected tablet profile size")
        for j in range(0, len(rows), 64):
            validate(rows[j : j + 64], model, minimum=1)
        if "pen_lora" in base and torch.count_nonzero(base["pen_lora"]["down"]):
            raise ValueError("Expected a frozen tablet prompt")
        emb = base["semb"].to(DEVICE)
        examples.append(
            sorted(
                [example(model, q, w, emb) for q, w, _ in rows],
                key=lambda item: item[0].size(1),
            )
        )

    def stack(k):
        return torch.cat([s[k] for s in states]).to(DEVICE)

    style = model.net.semb_proj(stack("semb")) + model.net.src_emb[1:2] + stack("delta")
    return states, examples, style, stack("keys")


def fit(root, ids, dest, budget=180, steps=1536, seed=961):
    if (
        not ids
        or len(ids) != len(set(ids))
        or not 0 < budget <= 180
        or not 1 <= steps <= 5000
    ):
        raise ValueError("Invalid budget, steps or writer ids")
    model = ink.pen_model()
    cuda = torch.device(DEVICE).type == "cuda"
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    torch.manual_seed(seed)
    net = frozen_backbone(model.net)
    if cuda:
        net.gru.train()
        net.gru.dropout = 0.0
    states, examples, style, keys = load(root, ids, model)
    params = [torch.nn.Parameter(torch.zeros_like(x)) for x in (style, keys)]
    ema = [torch.zeros_like(p) for p in params]
    opt = torch.optim.AdamW(
        [dict(params=[p], lr=lr) for p, lr in zip(params, [0.004, 0.008])],
        weight_decay=0.01,
    )
    dest.mkdir(exist_ok=True, parents=True)

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter() - start

    prep = clock()
    print(json.dumps(dict(prep=prep, writers=ids, device=DEVICE)), flush=True)
    rng = np.random.default_rng(seed)
    # Bucket draws by length quantile to reduce GPU padding. Choose one word per writer.
    counts = np.array([len(row) for row in examples])
    elapsed = prep
    last = 0
    history = []
    checkpoint = 0
    for step in range(1, steps + 1):
        if elapsed >= budget - min(2.0, budget * 0.1):
            break
        indices = np.floor(rng.random() * counts).astype(int)
        x, c = pack([row[j] for row, j in zip(examples, indices, strict=True)])
        t = torch.randint(18, 94, (len(ids),), device=DEVICE)
        a = ALPHA_BAR.to(DEVICE)[t, None, None]
        z = a.sqrt() * x + (1 - a).sqrt() * torch.randn_like(x)
        opt.zero_grad(set_to_none=True)
        delta, offset = params
        memory = torch.cat(
            [net.enc.sink[None].expand(len(ids), -1, -1), keys + offset], dim=1
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            xy, lift = net(z, t, c, style + delta, torch.zeros_like(x), memory)
        loss = (
            error(x, xy, lift, c["mask"])
            + 0.012 * delta.square().mean(1)
            + 0.006 * offset.square().mean((1, 2))
        )
        loss.sum().backward()
        clip_rows(params)
        opt.step()
        with torch.no_grad():
            for moving, p in zip(ema, params):
                moving.lerp_(p, max(0.05, 1.0 / step))
        history.append(loss.detach().mean())
        last = step
        if step % 4 == 0 or step == steps:
            elapsed = clock()
        if step in STEPS or step == steps or elapsed >= budget - min(2.0, budget * 0.1):
            change, shift = [v.cpu() for v in ema]
            if not all(torch.isfinite(v).all() for v in [change, shift]):
                raise FloatingPointError("Nonfinite learned profile")
            for j, (i, s) in enumerate(zip(ids, states)):
                value = dict(
                    s,
                    delta=s["delta"] + change[j : j + 1],
                    keys=s["keys"] + shift[j : j + 1],
                )
                target = dest / f"{i}-{step}.pt"
                temp = target.with_suffix(".tmp")
                torch.save(value, temp)
                temp.replace(target)
            checkpoint = step
            print(
                json.dumps(
                    dict(
                        step=step,
                        seconds=clock(),
                        loss=float(torch.stack(history).mean()),
                        delta=float(change.norm(dim=1).mean()),
                        key=float(shift.flatten(1).norm(dim=1).mean()),
                        mib=torch.cuda.max_memory_allocated() // 2**20 if cuda else 0,
                    )
                ),
                flush=True,
            )
            history.clear()
    if not checkpoint:
        raise TimeoutError("No completed training checkpoint within budget")
    print(
        json.dumps(dict(last=last, checkpoint=checkpoint, seconds=clock())), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=1)
    p.add_argument("--steps", type=int, default=1536)
    p.add_argument("--budget", type=float, default=180)
    args = p.parse_args()
    torch.set_num_threads(2)
    fit(
        args.root,
        list(range(args.start, args.stop)),
        args.dest,
        args.budget,
        args.steps,
    )
