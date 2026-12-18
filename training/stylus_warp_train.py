"""Paired factorial training. One optimizer schedule, draw stream and validation split."""

from pathlib import Path
import sys
import time
import json
import numpy as np
import torch

if __package__:
    from .stylus_warp import Warp, ARMS, SEEDS, deform, normalized
else:
    from stylus_warp import Warp, ARMS, SEEDS, deform, normalized


def augment(x, noise):
    # At most 7.6% width, .072 height shear, .025 vertical curvature.
    # No point noise, independent rotation of strokes or modification of lifts.
    scale = x.new_tensor([0.4, 0.30, 0.32, 0.28, 0.27, 0.25, 0.4, 0.32])
    return normalized(deform(x, noise * scale))


def error(pred, truth, lifts):
    # Symmetric Chamfer, with mild shape priors. Pairs differ in length and pen
    # order, so per-index regression would pull loops in different directions.
    d = torch.cdist(pred, truth)
    contour = 0.5 * (d.amin(1).mean(1) + d.amin(2).mean(1))

    def width(a):
        return (a[:, :, 0].amax(1) - a[:, :, 0].amin(1)).clamp_min(0.1).log()

    ygap = (pred[:, :, 1].sort().values - truth[:, :, 1].sort().values).abs().mean(1)

    def slope(a, up):
        diff = a[:, 1:] - a[:, :-1]
        unit = diff / diff.norm(dim=-1, keepdim=True).clamp_min(0.005)
        weights = unit[:, :, 1].relu().square() * (1 - up[:, :-1])
        return (weights * unit[:, :, 0]).sum(1) / weights.sum(1).clamp_min(1.0)

    tilt = (slope(pred, lifts[0]) - slope(truth, lifts[1])).abs()
    return contour + 0.035 * (
        width(pred) - width(truth)
    ).abs() + 0.15 * ygap + 0.035 * tilt, contour


def fit(root, data, arm, seed, steps):
    start = time.monotonic()
    device = data["text"].device
    cuda = device.type == "cuda"
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 824)
    size = arm.split("_")[0]
    net = Warp(size).to(device)
    train = (~data["hold"]).nonzero().flatten()
    valid = data["hold"].nonzero().flatten()
    mean = data["style"][train].mean(0)
    std = data["style"][train].std(0).clamp_min(0.008)
    style = ((data["style"] - mean) / std).clamp(-4, 4)
    optim = torch.optim.AdamW(net.parameters(), lr=0.00045, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optim, 0.00045, total_steps=steps, pct_start=0.1
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    batch = 64
    last = []
    for step in range(steps):
        ids = train[torch.randint(len(train), (batch,), device=device, generator=gen)]
        cols = torch.randint(5, (batch,), device=device, generator=gen)
        src = data["source"][ids, cols]
        truth = data["target"][ids]
        # A fraction of original words regularize the learned correction.
        real = torch.rand((batch, 1, 1), device=device, generator=gen) < 0.18
        src = torch.where(real, truth, src)
        xy = normalized(src[:, :, :2])
        noise = torch.rand((batch, 8), device=device, generator=gen) * 2 - 1
        if arm.endswith("_aug"):
            xy = augment(xy, noise)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            warp = net(xy, src[:, :, 2], data["text"][ids], style[ids])
        result = normalized(deform(xy, warp))
        loss, _ = error(
            result, normalized(truth[:, :, :2]), (src[:, :, 2], truth[:, :, 2])
        )
        weights = torch.where(
            real.flatten(), 1.0, 1 - 0.5 * data["cer"][ids].clamp(max=1)
        )
        loss = (loss * weights).mean() + 0.006 * warp.square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
        schedule.step()
        last.append(loss.detach())
        if (step + 1) % 200 == 0 or step == steps - 1:
            val = float(torch.stack(last).mean())
            if not np.isfinite(val):
                raise FloatingPointError(arm)
            print(arm, seed, step + 1, val, flush=True)
            last = []
    net.eval()
    with torch.no_grad():
        src = data["source"][valid, 0]
        truth = data["target"][valid]
        xy = normalized(src[:, :, :2])
        p = net(xy, src[:, :, 2], data["text"][valid], style[valid])
        pred = normalized(deform(xy, p))
        raw, fit = [
            float(
                error(z, normalized(truth[:, :, :2]), (src[:, :, 2], truth[:, :, 2]))[
                    1
                ].mean()
            )
            for z in [xy, pred]
        ]
    dest = root / "weights"
    dest.mkdir(exist_ok=True)
    label = f"{arm}-{seed}"
    torch.save(
        dict(size=size, weights=net.cpu().state_dict(), mean=mean.cpu(), std=std.cpu()),
        dest / (label + ".pt"),
    )
    record = dict(
        seed=seed,
        arm=arm,
        steps=steps,
        parameters=sum(t.numel() for t in net.parameters()),
        seconds=time.monotonic() - start,
        device=str(device),
        peak_mib=torch.cuda.max_memory_allocated() // 2**20 if cuda else 0,
        raw=raw,
        fit=fit,
    )
    (dest / (label + ".json")).write_text(json.dumps(record, allow_nan=False))
    print(json.dumps(record), flush=True)


def train(root, steps):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(root / "train.npz") as f:
        data = {k: torch.from_numpy(f[k]).to(device) for k in f.files}
    for seed in SEEDS:
        for arm in ARMS:
            fit(root, data, arm, seed, steps)


if __name__ == "__main__":
    train(Path(sys.argv[1]), int(sys.argv[2]))
