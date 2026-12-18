"""Private diffusion conditioning optimization. No modification of model weights."""

import torch
from torch.nn import functional as F
from training.fit_style import example
from training.fit_lora import frozen_backbone, validate
from scrawler.text_model import ALPHA_BAR


def refine(model, base, fit, steps=32):
    validate(fit, model)
    net = frozen_backbone(model.net)
    device = net.src_emb.device
    if device.type == "cuda":
        net.gru.train()
        net.gru.dropout = 0.0
    semb = base["semb"].to(device)
    style = net.semb_proj(semb) + net.src_emb[1:2] + base["delta"].to(device)
    bank = base["keys"].to(device)
    slots = torch.nn.Parameter(torch.zeros_like(bank))
    offset = torch.nn.Parameter(torch.zeros_like(style))
    opt = torch.optim.AdamW(
        [dict(params=[offset], lr=0.018), dict(params=[slots], lr=0.024)],
        weight_decay=0.01,
    )
    examples = [example(model, q, w, semb) for q, w, _ in fit]
    for i in range(steps):
        x, cond = examples[i % len(examples)]
        gen = torch.Generator().manual_seed(1014 + i)
        t = torch.randint(18, 94, (1,), generator=gen).to(device)
        a = ALPHA_BAR[t]
        z = a.sqrt() * x + (1 - a).sqrt() * torch.randn(x.shape, generator=gen).to(
            device
        )
        keys = torch.cat([net.enc.sink[None], bank + slots], dim=1)
        hint = torch.zeros_like(x)
        if i % 3 != 0:
            with torch.no_grad():
                xy, up = net(z, t, cond, style + offset, hint, keys)
                hint = torch.cat([xy, torch.tanh(up[..., None] / 2)], dim=-1)
        xy, up = net(z, t, cond, style + offset, hint, keys)
        move = F.smooth_l1_loss(xy.contiguous(), x[:, :, :2].contiguous())
        lift = F.binary_cross_entropy_with_logits(
            up.contiguous(), (x[:, :, 2].contiguous() + 1) / 2
        )
        loss = (
            move
            + 0.06 * lift
            + 0.012 * offset.square().mean()
            + 0.006 * slots.square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([offset, slots], 0.2, error_if_nonfinite=True)
        opt.step()
    return dict(
        base,
        delta=base["delta"] + offset.detach().cpu(),
        keys=base["keys"] + slots.detach().cpu(),
    )
