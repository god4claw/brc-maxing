"""Private LoRA branches of the Russian Scrawler site model."""

from copy import copy
from pathlib import Path
import json

import torch
from torch import nn
from torch.nn import functional as F


def backbone_id():
    weights = Path(__file__).resolve().parents[1] / "scripts/weights.json"
    return json.loads(weights.read_text(encoding="utf-8"))[
        "ckpt_dl/u3ref/fp16/step060000_fp16.pt"
    ]


class PenProjection(nn.Module):
    """Residual after the bidirectional GRU. The original projection is read-only."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        nn.init.kaiming_uniform_(self.down, a=5**0.5)
        self.up = nn.Parameter(base.weight.new_zeros(base.out_features, rank))

    def forward(self, features):
        return self.base(features) + F.linear(F.linear(features, self.down), self.up)

    def export(self):
        return dict(
            version=1,
            backbone=backbone_id(),
            down=self.down.detach().cpu().clone(),
            up=self.up.detach().cpu().clone(),
        )


def factors(bundle):
    if (
        not isinstance(bundle, dict)
        or set(bundle) != {"version", "backbone", "down", "up"}
        or bundle["version"] != 1
        or bundle["backbone"] != backbone_id()
    ):
        raise ValueError("Адаптер от другой версии генератора.")
    a, b = bundle["down"], bundle["up"]
    if not all(
        isinstance(t, torch.Tensor)
        and t.dtype == torch.float32
        and t.ndim == 2
        and t.layout == torch.strided
        for t in (a, b)
    ):
        raise ValueError("Некорректные матрицы адаптера.")
    if (
        a.shape[0] not in (2, 4, 8)
        or a.shape[1] != 1024
        or b.shape != (384, a.shape[0])
        or not all(torch.isfinite(t).all() and t.abs().max() <= 2 for t in (a, b))
    ):
        raise ValueError("Проверьте размер и значения матриц адаптера.")
    return a, b


def adapted(model, bundle):
    """A request gets its own projection. Never patch the cached backbone."""
    a, b = factors(bundle)
    if getattr(model, "kind", None) != "site":
        raise ValueError("Нужен русский генератор Scrawler site.")
    local = copy(model)
    local.net = copy(model.net)
    local.net._modules = model.net._modules.copy()
    base = model.net.gout
    layer = copy(base)
    layer._parameters = base._parameters.copy()
    with torch.no_grad():
        delta = b.to(base.weight) @ a.to(base.weight)
        layer.weight = nn.Parameter(base.weight + delta, requires_grad=False)
    local.net.gout = layer
    return local
