"""Measure unscaled word boxes and spaces in grid units on the exported outlines."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app import pen, styles
from app.lettering import GRID


def spaces(row, count):
    """Measure the largest empty horizontal intervals between ink envelopes."""
    boxes = sorted((min(p[0] for p in path), max(p[0] for p in path)) for path in row)
    right = boxes[0][1]
    empty = []
    for left, end in boxes[1:]:
        if left > right:
            empty.append((left - right, left))
        right = max(right, end)
    if len(empty) < count:
        raise ValueError("Не удалось разделить слова.")
    return [
        w / GRID
        for w, x in sorted(sorted(empty, reverse=True)[:count], key=lambda v: v[1])
    ]


def render(style, texts, seed):
    for start in range(0, len(texts), 16):
        batch = texts[start : start + 16]
        pages, warnings, meta = pen.generate(
            "\n".join(batch), style, lambda _: None, seed, 6
        )
        if warnings or len(meta["proof_rows"]) != len(batch):
            raise ValueError("Проверьте предупреждения и переносы строк в выборке.")
        for row in meta["proof_rows"]:
            yield pages[row["page"] - 1][row["start"] : row["end"]]


def evaluate(manifest, model):
    cfg = json.loads(manifest.read_text(encoding="utf-8"))
    labels = json.loads((manifest.parent / cfg["labels"]).read_text(encoding="utf-8"))
    groups = cfg["groups"]
    style = styles.Style(model, "georg")
    words, bounds = [], []
    for image, text, left, top, right, bottom in labels:
        cell = cfg["cells"][image]
        mask = cv2.imdecode(np.fromfile(manifest.parent / image, dtype=np.uint8), 0)
        if mask is None or not (
            0 <= left < right <= mask.shape[1]
            and 0 <= top < bottom <= mask.shape[0]
            and cell > 0
        ):
            raise ValueError("Проверьте разметку и масштаб клетки.")
        y, x = np.nonzero(mask[top:bottom, left:right] < 128)
        if len(x) < 8:
            raise ValueError("Не найдены штрихи.")
        bounds.append(
            np.array([np.ptp(x), np.ptp(y), left + x.min(), left + x.max()]) / cell
        )
        words.append(text)
    if not groups or any(
        len(group) < 2
        or any(i < 0 or i >= len(words) for i in group)
        or len({labels[i][0] for i in group}) != 1
        for group in groups
    ):
        raise ValueError("Укажите группы соседних слов с одного листа.")
    phrases = [" ".join(words[i] for i in group) for group in groups]
    expected = np.array(
        [
            bounds[j][2] - bounds[i][3]
            for group in groups
            for i, j in zip(group, group[1:])
        ]
    )
    if (expected <= 0).any():
        raise ValueError("Проверьте порядок и границы слов.")
    sizes, gaps = [], []
    for seed in (923, 451, 892):
        sizes.append(
            [
                np.ptp(np.concatenate(row), 0) / GRID
                for row in render(style, words, seed)
            ]
        )
        gaps.append(
            [
                v
                for row, g in zip(render(style, phrases, seed), groups)
                for v in spaces(row, len(g) - 1)
            ]
        )
    return dict(
        words=len(words),
        gaps=len(expected),
        size_mae=np.abs(sizes - np.array(bounds)[:, :2]).mean(axis=(0, 1)).tolist(),
        gap_mae=float(np.abs(gaps - expected).mean()),
        gap_median=float(np.median(gaps)),
        target_gap_median=float(np.median(expected)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    for model in args.models:
        print(json.dumps(evaluate(args.manifest, model)))
