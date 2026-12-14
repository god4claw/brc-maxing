"""Generate a short pen trajectory between two known ends of a letter connection."""

from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .transfer import features

ALPHABET = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "joins-v1.pt"
HALF = 4
CONTEXT = 10


class JoinNet(nn.Module):
    """Condition on incoming/outgoing motion, endpoint displacement, letter pair and hand statistics."""

    def __init__(self):
        super().__init__()
        self.char = nn.Embedding(len(ALPHABET) + 1, 10)
        self.body = nn.Sequential(
            nn.Linear(CONTEXT * 6 + 2 + 5 + 20, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.path = nn.Linear(64, (2 * HALF - 1) * 2)
        self.lift = nn.Linear(64, 1)

    def forward(self, motion, chars):
        h = self.body(torch.cat([motion, self.char(chars).flatten(1)], dim=1))
        return self.path(h).reshape(len(h), -1, 2), self.lift(h).squeeze(1)


def windows(q, labels, style, centres):
    left = centres - HALF
    right = centres + HALF
    t = np.arange(CONTEXT)
    ids = np.column_stack([left[:, None] - t, right[:, None] + 1 + t])
    motion = q[ids].copy()
    motion[:, :, 2] = q[ids - 1, 2]
    motion[:, :, :2] = np.clip(motion[:, :, :2] * 20, -3, 3)
    xy = q[:, :2].cumsum(axis=0)
    offset = xy[right] - xy[left]
    hand = (np.asarray(style) - [0, 0, 0.4, 0.35, 0.34]) * [2, 2, 4, 2, 4]
    x = np.column_stack(
        (motion.reshape(len(centres), -1), offset * 4, np.tile(hand, (len(centres), 1)))
    )
    chars = np.column_stack((labels[left], labels[right]))
    base = xy[left, None] + np.arange(1, 2 * HALF)[None, :, None] * offset[:, None] / (
        2 * HALF
    )
    return x.astype("f"), chars.astype("int64"), base, xy


@lru_cache(maxsize=1)
def network():
    if not WEIGHTS.is_file():
        return None
    net = JoinNet()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval()


@torch.inference_mode()
def propose(q, style, text, durations):
    """Bridge only short internal gaps near a predicted transition. Keep the unmodified line as a candidate."""
    if style is None or sum(durations) != len(q):
        return None
    f = features(q)
    if f is None or f[3] <= style[3] + 0.025:
        return None
    labels = np.repeat([ALPHABET.find(c.lower()) + 1 for c in text], durations)
    lifts = np.flatnonzero(q[:-1, 2] > 0.5)
    margin = CONTEXT + HALF + 1
    centres = np.array(
        [
            i
            for i in lifts
            if margin < i < len(q) - margin
            and min(labels[i - HALF], labels[i + HALF]) > 1
            and labels[i - HALF] != labels[i + HALF]
            and np.linalg.norm(q[i + 1, :2]) < 0.24
            and np.sum(np.abs(lifts - i) < 2 * HALF + 1) == 1
        ],
        dtype=int,
    )
    if not len(centres):
        return None
    net = network()
    if net is None:
        return None
    x, chars, base, xy = windows(q, labels, style, centres)
    residual, logits = net(torch.from_numpy(x), torch.from_numpy(chars))
    ok = np.flatnonzero(logits.sigmoid().numpy() < 0.42)
    if not len(ok):
        return None
    result = q.copy()
    budget = max(
        1,
        round(
            (f[3] - style[3]) * np.linalg.norm(q[1:, :2][q[:-1, 2] < 0.5], axis=1).sum()
        ),
    )
    for k in ok[np.argsort(logits.numpy()[ok])[:budget]]:
        i = centres[k]
        part = base[k] + residual[k].numpy() * 0.1
        whole = np.vstack([xy[i - HALF], part, xy[i + HALF]])
        if np.max(np.linalg.norm(np.diff(whole, axis=0), axis=1)) > 0.115:
            continue
        xy[i - HALF + 1 : i + HALF] = part
        result[i, 2] = 0
    if np.array_equal(result[:, 2], q[:, 2]):
        return None
    result[1:, :2] = np.diff(xy, axis=0)
    return result
