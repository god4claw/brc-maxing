"""Experimental, per-writer conditioning. Never modify a shared projection."""

from collections import defaultdict
import torch
from torch import nn
from training import fit_lora
from training.fit_style import example


class ContextProjection(nn.Module):
    """Residual transformer over the already ordered and contextualized BiGRU states."""

    def __init__(self, base, width=32):
        super().__init__()
        self.base = base
        self.residual = nn.Sequential(
            nn.Linear(base.in_features, width, bias=False),
            nn.TransformerEncoderLayer(
                width,
                4,
                2 * width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            nn.LayerNorm(width),
            nn.Linear(width, base.out_features, bias=False),
        ).to(base.weight)
        nn.init.zeros_(self.residual[-1].weight)

    def forward(self, x):
        return self.base(x) + self.residual(x)


def train(model, fit, steps):
    state = fit_lora.prompt(fit)
    net = fit_lora.frozen_backbone(model.net)
    device = net.src_emb.device
    if device.type == "cuda":
        net.gru.train()
        net.gru.dropout = 0.0
    net.gout = ContextProjection(net.gout)
    params = list(net.gout.residual.parameters())
    optimizer = torch.optim.AdamW(params, lr=0.00045, weight_decay=0.01)
    semb = state["semb"].to(device)
    style = net.semb_proj(semb) + net.src_emb[1:2]
    keys = torch.cat([net.enc.sink[None], state["keys"].to(device)], 1)
    examples = [example(model, q, w, semb) for q, w, _ in fit]
    for i in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = fit_lora.denoise_loss(net, style, keys, examples[i % len(fit)], 1014 + i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.15, error_if_nonfinite=True)
        optimizer.step()
    return state, net.gout.eval()


class CharacterBank:
    """Estimated letter-aligned windows of reference keys, indexed by neighbours."""

    @torch.no_grad()
    def __init__(self, model, fit):
        self.items = defaultdict(list)
        self.bytes = 0
        for seq, text, _ in fit:
            ref = model.reference(seq, text)
            keys = ref["keys"][0, 1:]
            durations = torch.tensor(
                model._durations(text, ref["semb"]), dtype=torch.float32
            )
            ends = (durations.cumsum(0) * len(keys) / durations.sum()).round().tolist()
            start = 0
            padded = " " + text.casefold() + " "
            for i, (c, end) in enumerate(zip(text, ends, strict=True)):
                end = int(end)
                if c.isalpha() and end > start:
                    window = keys[start:end].clone()
                    self.items[c.casefold()].append((padded[i], padded[i + 2], window))
                    self.bytes += window.numel() * window.element_size()
                start = end

    def keys(self, text, global_keys):
        padded = " " + text.casefold() + " "
        pieces = [global_keys]
        for i, c in enumerate(text.casefold()):
            candidates = self.items.get(c, ())
            if not candidates:
                continue

            def score(v):
                return int(padded[i] == v[0]) + int(padded[i + 2] == v[1])

            for _, _, window in sorted(candidates, key=score, reverse=True)[:2]:
                n = min(len(window), max(1, 48 // len(text)))
                idx = (
                    torch.linspace(0, len(window) - 1, n, device=window.device)
                    .round()
                    .long()
                )
                pieces.append(window[idx][None])
        return torch.cat(pieces, dim=1)
