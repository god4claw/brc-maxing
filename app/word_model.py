"""Word-conditioned spacing and local control-point residuals for private profiles."""

import numpy as np
import torch as t
from torch import nn


class WordNet(nn.Module):
    def __init__(self, v, kind):
        super().__init__()
        self.kind = kind
        self.embed = nn.Embedding(v, 40, padding_idx=0)
        self.proj = nn.Linear(40 + 4, 96)
        if kind == "local":
            self.seq = nn.Sequential(
                nn.Conv1d(96, 96, 3, padding=1), nn.GELU(), nn.Conv1d(96, 96, 1)
            )
        else:
            self.seq = nn.GRU(
                96, 48, num_layers=2, batch_first=True, bidirectional=True, dropout=0.08
            )
        width = 96
        self.head = nn.Sequential(
            nn.Linear(width + 96, 128),
            nn.SiLU(),
            nn.Dropout(0.07),
            nn.Linear(128, 18 * 2 + 1),
        )

    def forward(self, token):
        pos = t.arange(token.shape[1], device=token.device)[None, :].float()
        length = (token > 0).sum(1, keepdim=True)
        feat = t.stack(
            [
                pos / length,
                (length - 1 - pos) / length,
                (pos == 0).expand_as(token).float(),
                (pos == length - 1).float(),
            ],
            2,
        )
        x = self.proj(t.cat([self.embed(token), feat], -1)) * (token > 0).unsqueeze(-1)
        if self.kind == "local":
            h = self.seq(x.transpose(1, 2)).transpose(1, 2)
        else:
            h = self.seq(x)[0]
        a = self.head(t.cat([h, x], 2))
        return 0.175 * a[:, :, :-1].reshape(*token.shape, 18, 2).tanh(), a[:, :, -1]


def _restore(vocab, kind, weights):
    with t.device("meta"):
        net = WordNet(vocab, kind)
    if not isinstance(weights, dict) or any(
        not isinstance(x, t.Tensor) or x.dtype != t.float32 or not t.isfinite(x).all()
        for x in weights.values()
    ):
        raise ValueError("Повреждены веса модели слова.")
    try:
        net.load_state_dict(weights, strict=True, assign=True)
    except RuntimeError as err:
        raise ValueError("Неверная размерность модели слова.") from err
    return net.eval().requires_grad_(False)


class WordAdapter:
    """Two independent fits per head. The recurrent head sees the full word."""

    def __init__(self, style, weights):
        if (
            style.offsets is None
            or not isinstance(weights, dict)
            or set(weights) != {"local", "bridge"}
            or any(
                not isinstance(row, list) or len(row) != 2 for row in weights.values()
            )
            or any(sum(map(len, strokes)) > 18 for strokes in style.script.values())
        ):
            raise ValueError("Несовместимый профиль слова.")
        self.vocab = style.offsets.ids
        self.nets = {
            kind: [_restore(len(self.vocab) + 1, kind, x) for x in states]
            for kind, states in weights.items()
        }

    @t.inference_mode()
    def predict(self, style, w, seed):
        # The sequence length and padding match training, including the backward state.
        if not (
            1 < len(w) <= 16
            and w.isalpha()
            and all(c in self.vocab and ("А" <= c <= "я" or c in "ёЁ") for c in w)
        ):
            return None, None
        tok = t.zeros((1, 16), dtype=t.long)
        tok[0, : len(w)] = t.tensor([self.vocab[c] for c in w])
        delta = t.stack([net(tok)[0] for net in self.nets["local"]]).mean(0)[0].numpy()
        joins = (
            t.stack([net(tok)[1] for net in self.nets["bridge"]])
            .mean(0)[0]
            .sigmoid()
            .numpy()
        )
        rng = np.random.default_rng(seed + 8713)
        _vary_forms(style, w, delta, rng)
        gap = 0.35 * np.clip(
            (0.7 - joins) * 0.16 + rng.normal(0, 0.026, 16), -0.07, 0.1
        )
        return delta, gap


def _vary_forms(style, w, delta, rng):
    """Sample a single coherent word variant, backing off to observed letter joins."""
    bank = style.forms.get(w)
    cursor = 0
    idx = int(rng.integers(len(bank))) if bank else 0
    for i, c in enumerate(w):
        n = len(style.script[c])
        key = (w[i - 1] if i else "", c, w[i + 1 : i + 2])
        if bank and len(bank) > 1:
            forms = [f[cursor : cursor + n] for f in bank]
        else:
            forms = style.contexts.get(key, [])
            if len(forms) < 2:
                forms = style.contexts.get((key[0], c, None), [])
            if len(forms) < 2:
                forms = style.contexts.get((None, c, key[-1]), [])
        cursor += n
        if len(forms) < 2:
            continue
        a = np.stack([np.vstack(f) for f in forms])
        a -= a.mean(1, keepdims=True)
        shape = a[idx if bank and len(bank) > 1 else rng.integers(len(a))] - a.mean(0)
        # A single low-frequency displacement field, avoiding point noise.
        pieces = np.split(shape, np.cumsum(list(map(len, style.script[c])))[:-1])
        for h in pieces:
            for _ in range(2):
                h[1:-1] = h[:-2] * 0.23 + 0.54 * h[1:-1] + 0.23 * h[2:]
        delta[i, : len(shape)] += 0.38 * np.clip(shape, -0.25, 0.25)


def bridge(left, right, rng):
    # endpoint on the left, nearest reachable point of the following stroke
    p = left[-1]
    i = np.argmin(np.linalg.norm(right - p, axis=1))
    v = right[i] - p
    length = np.linalg.norm(v)
    if (
        length < 0.055
        or length > 0.55
        or not (-0.64 < p[1] < 0.29 and -0.05 < v[0] < 0.46 and -0.52 < v[1] < 0.20)
    ):
        return left
    if rng.random() < 0.13:
        return left
    u = v / length
    a = left[-1] - left[-min(4, len(left))]
    a /= max(np.linalg.norm(a), 1e-8)
    b = right[min(i + 3, len(right) - 1)] - right[max(0, i - 3)]
    b /= max(np.linalg.norm(b), 1e-8)
    if a @ u < -0.56:
        return left
    if b @ u < 0:
        b = -b
    t = np.linspace(0, 1, 10)[1:, None]
    h = length * rng.uniform(0.25, 0.42)
    mid1 = h * (0.62 * a + 0.38 * u)
    mid2 = v - h * (0.6 * b + 0.4 * u)
    return np.vstack(
        [left, p + 3 * t * (1 - t) ** 2 * mid1 + 3 * t * t * (1 - t) * mid2 + t**3 * v]
    )
