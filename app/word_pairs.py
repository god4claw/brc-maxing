"""Optional additional candidates composed from two different handwriting samples."""

import numpy as np
import torch

from . import script


class WordPairs:
    def __init__(self, data, reader):
        if not isinstance(data, dict) or not 1 <= len(data) <= 1024:
            raise ValueError("Повреждён словарь пар.")
        self.words = {}
        for word, item in data.items():
            if (
                not isinstance(word, str)
                or not word.isalpha()
                or not reader.supports(word)
                or not isinstance(item, dict)
                or set(item) != {"aspect", "samples"}
                or type(item["aspect"]) is not float
                or not -2 < item["aspect"] < 4
                or not isinstance(item["samples"], list)
                or not 2 <= len(item["samples"]) <= 8
            ):
                raise ValueError("Неверные данные слова.")
            samples = []
            for arr in item["samples"]:
                if (
                    not isinstance(arr, torch.Tensor)
                    or arr.dtype != torch.float32
                    or arr.ndim != 2
                    or arr.shape[1] != 3
                    or not 4 <= len(arr) <= 1536
                    or not arr.isfinite().all()
                    or arr.abs().max() > 16
                ):
                    raise ValueError("Неверная траектория слова.")
                a = arr.detach().cpu().numpy()
                if (
                    a[0, 0] != 1
                    or not np.isin(a[:, 0], [0, 1]).all()
                    or min(np.ptp(a[:, 1:], axis=0)) < 0.1
                ):
                    raise ValueError("Неверные границы штрихов.")
                parts = np.split(a[:, 1:], np.flatnonzero(a[:, 0])[1:])
                if any(
                    len(p) < 3
                    or np.linalg.norm(np.diff(p, axis=0), axis=1).max() > 0.21
                    for p in parts
                ):
                    raise ValueError("Пропуск в траектории.")
                samples.append(parts)
            self.words[word] = (item["aspect"], samples)

    @staticmethod
    def draw(word, ps, seed, cadence):
        # Shared smooth field across all strokes. Its derivative vanishes
        # at every knot, so touching strokes cannot break apart there.
        rng = np.random.default_rng([seed, 81297])
        xy = np.vstack(ps).astype(float)
        x, y = xy.T
        width = np.ptp(x)
        u = (x - x.min()) * (len(word) - 1) / width
        a = u.astype(int).clip(0, len(word) - 2)
        f = (1 - np.cos((u - a) * np.pi)) * 0.5
        variation = rng.normal(size=(len(word), 3)).clip(-1.65, 1.65) * [
            0.062,
            0.047,
            0.048,
        ]
        dx, dy, lean = (
            variation[a] * (1 - f[:, None]) + variation[a + 1] * f[:, None]
        ).T
        x = x + dx + lean * (y + 0.5)
        y = y + dy
        sx, sy, shear, slope = cadence
        q = np.column_stack([sx * x + shear * y, sy * y + slope * (x - width * 0.5)])
        return np.split(q, np.cumsum(list(map(len, ps)))[:-1])

    def extend(self, word, seed, cadence, clean):
        _, samples = self.words[word]
        rng = np.random.default_rng([seed, 32176])
        for i, k in enumerate(rng.permutation(len(samples))[:3]):
            paths = self.draw(word, samples[k], seed + 571 * i, cadence)
            noise = script.evaluate(paths, word)
            if noise < 1:
                clean.append((noise, paths, max(0, len(word) - len(paths))))

    def adjust(self, word, groups, losses, reading, original_count):
        # Give the existing winner a small margin. Bound how much a closer
        # aspect ratio can compensate for a worse reading score.
        aspect, _ = self.words[word]
        best = int(np.argmin(losses[:original_count]))
        sizes = np.array([np.ptp(np.vstack(p), axis=0) for p in groups]).clip(0.01)
        error = np.abs(np.log(sizes[:, 0] / sizes[:, 1]) - aspect)
        score = losses + 0.30 * np.minimum(error, 0.5)
        score[best] -= 0.02
        score[reading > reading[best] + 0.13] = np.inf
        return score
