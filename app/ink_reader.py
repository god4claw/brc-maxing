"""Small writer-specific visual check for ranking already composed candidates."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


from .hand_variation import silhouette


def density_features(word, i):
    """Context at this position, including the vertical extent of the word."""
    a, c, b = ("^" + word + "$")[i : i + 3]
    below = any(x in "рзудфцщ" for x in word)
    above = any(x.isupper() or x in "бвфйё" for x in word)
    band = str(int(below)) + str(int(above))
    return [
        "*",
        "b" + band,
        "c" + c,
        "l" + a,
        "r" + b,
        "p" + a + c,
        "q" + c + b,
        "k" + band + c,
        "i" + band + a + c,
        "o" + band + c + b,
        "a" + str(min(i, 3)) + band,
        "z" + str(min(len(word) - i - 1, 3)) + band,
    ]


def ink_density(paths, n):
    """Summarise the pen trace in four columns per letter, without cutting joins."""
    img = silhouette(paths, n).reshape(32, -1)
    small = cv2.resize(img, (n * 4, 12), interpolation=cv2.INTER_AREA)
    phases = small.reshape(12, n, 4).transpose(1, 0, 2).reshape(n, 48)
    return phases / max(1e-8, np.sqrt(np.mean(phases**2)))


def density_cost(coef, word, groups):
    """Bound the influence of the predicted envelope on the reading loss."""
    expected = np.stack(
        [
            sum(coef[k] for k in density_features(word, i) if k in coef)
            for i in range(len(word))
        ]
    ).clip(0, 3)
    predicted = np.stack([ink_density(paths, len(word)) for paths in groups])
    distance = 1 - (predicted * expected).mean((1, 2)) / max(
        1e-8, np.sqrt(np.mean(expected**2))
    )
    return np.clip(3.2 * (distance - distance.min()), 0, 0.38)


def parts(word):
    yield "^" + word[0]
    yield word[-1] + "$"
    yield from word
    for i in range(len(word) - 1):
        yield word[i : i + 2]


def components(paths, diameter=0.165):
    """Measure separate visible marks at a fixed pen resolution, before layout."""
    ink = np.vstack(paths)
    origin = ink.min(0)
    scale = 9 / diameter
    size = np.ceil(np.ptp(ink, axis=0) * scale + 20)
    if not np.isfinite(size).all() or size.max() > 8192 or size.prod() > 4_000_000:
        raise ValueError("Слишком крупный образец слова.")
    mask = np.zeros(tuple(size.astype(int)[::-1]), np.uint8)
    strokes = [np.int32((p - origin) * scale + 10) for p in paths]
    cv2.polylines(mask, strokes, False, 1, 9)
    boxes = cv2.connectedComponentsWithStats(mask)[2]
    return int(np.sum(boxes[1:, 4] > 0.008 * mask.sum()))


def strip(paths, n, diameter=0.165):
    """Normalize on a common word scale without revealing the internal cuts."""
    a = np.vstack(paths)
    span = np.ptp(a, axis=0)
    width = 16 * n
    scale = min((width - 4) / max(span[0], 0.1), 29 / max(span[1], 0.1))
    sx = (width - 4) / max(span[0], 0.1)
    offset = np.array([width / 2, 16]) - (a.max(0) + a.min(0)) / 2 * [sx, scale]
    mask = np.zeros((96, 3 * width), np.uint8)
    curves = [np.rint((p * [sx, scale] + offset) * 3).astype(np.int32) for p in paths]
    cv2.polylines(
        mask, curves, False, 255, max(1, round(3 * scale * diameter)), cv2.LINE_AA
    )
    return cv2.resize(mask, (width, 32), interpolation=cv2.INTER_AREA)


def reader_net(classes):
    layers = []
    channels = 1
    for size, pool in [
        (32, (2, 2)),
        (48, (2, 2)),
        (64, (2, 1)),
        (80, (2, 1)),
        (96, (2, 1)),
    ]:
        for _ in range(2 if size in (48, 64) else 1):
            layers.extend(
                [
                    nn.Conv2d(channels, size, 3, padding=1, bias=False),
                    nn.BatchNorm2d(size),
                    nn.SiLU(),
                ]
            )
            channels = size
        layers.extend([nn.MaxPool2d(pool), nn.Dropout2d(0.075)])
    return nn.Sequential(*layers, nn.Conv2d(96, classes + 1, 1))


class InkReader:
    def __init__(self, data):
        if not isinstance(data, dict) or set(data) - {"continuity", "density"} != {
            "alphabet",
            "weights",
        }:
            raise ValueError("Повреждён профиль чтения.")
        self.density = None
        if "density" in data:
            table = data["density"]
            if (
                not isinstance(table, dict)
                or not 1 <= len(table) <= 8192
                or "*" not in table
                or any(
                    not isinstance(k, str)
                    or not 1 <= len(k) <= 5
                    or not isinstance(v, torch.Tensor)
                    or v.dtype != torch.float32
                    or v.shape != (48,)
                    or not torch.isfinite(v).all()
                    or v.abs().max() > 8
                    for k, v in table.items()
                )
            ):
                raise ValueError("Повреждён профиль распределения чернил.")
            self.density = {k: v.detach().cpu().numpy() for k, v in table.items()}
        self.continuity = None
        if "continuity" in data:
            config = data["continuity"]
            if not isinstance(config, dict) or set(config) != {"costs", "single"}:
                raise ValueError("Повреждён профиль связности.")
            costs, single = config["costs"], config["single"]
            if (
                not isinstance(costs, dict)
                or not 1 <= len(costs) <= 8192
                or not isinstance(single, list)
                or len(single) > 4096
                or any(
                    not isinstance(k, str)
                    or not 1 <= len(k) <= 2
                    or not isinstance(v, float)
                    or not abs(v) <= 8
                    for k, v in costs.items()
                )
                or any(
                    not isinstance(w, str) or not w.isalpha() or len(w) > 32
                    for w in single
                )
            ):
                raise ValueError("Некорректная статистика связности.")
            self.continuity = costs, set(single)
        alphabet = data["alphabet"]
        if (
            not isinstance(alphabet, str)
            or not alphabet.isalpha()
            or not 1 <= len(alphabet) <= 128
            or len(set(alphabet)) != len(alphabet)
        ):
            raise ValueError("Неверный алфавит чтения.")
        self.codes = {c: i + 1 for i, c in enumerate(alphabet)}
        self.net = reader_net(len(alphabet))
        saved = data["weights"]
        ref = self.net.state_dict()
        if not isinstance(saved, dict) or saved.keys() != ref.keys():
            raise ValueError("Неполные веса чтения.")
        for k, t in saved.items():
            if (
                not isinstance(t, torch.Tensor)
                or t.dtype != ref[k].dtype
                or t.shape != ref[k].shape
                or not torch.isfinite(t).all()
                or (k.endswith("running_var") and (t < 0).any())
            ):
                raise ValueError("Неверные веса чтения.")
        self.net.load_state_dict(saved)
        self.net.eval()

    def supports(self, word):
        return 3 <= len(word) <= 11 and all(c in self.codes for c in word.lower())

    @torch.inference_mode()
    def losses(self, word, groups):
        n = len(word)
        x = (
            torch.from_numpy(np.stack([strip(p, n) for p in groups])).float()[:, None]
            / 255.0
        )
        x = F.pad(x, (0, 16 * (11 - n)))
        logits = self.net(x).squeeze(2).permute(2, 0, 1)[: 4 * n]
        target = torch.tensor([self.codes[c] for c in word.lower()], dtype=torch.long)
        lengths = torch.full((len(x),), n, dtype=torch.long)
        loss = (
            F.ctc_loss(
                logits.log_softmax(2),
                target.repeat(len(x), 1),
                4 * lengths,
                lengths,
                reduction="none",
            ).numpy()
            / n
        )
        if self.continuity is None:
            return loss
        # A visible component may contain several touching pen strokes.
        # Only penalise pen lifts for words consistently written in one go.
        costs, single = self.continuity
        expected = max(1.0, 1 + sum(costs.get(k, 0) for k in parts(word)))
        cost = np.abs(np.array([components(p) for p in groups]) - expected)
        if word in single:
            cost += np.array([len(p) - 1 for p in groups])
        return loss + cost / n
