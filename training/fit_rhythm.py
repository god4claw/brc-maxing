"""Fit a notebook adapter from anonymous measurements in units of grid cells."""

import json
from pathlib import Path
import argparse

import numpy as np
import torch

from app.rhythm import Rhythm


def width_factors(style, labels):
    """Match observed advances to the base renderer at the same x-height."""
    from app import script

    buckets = [[], []]
    for _, word, _, height, cuts in labels:
        if (
            len(word) < 3
            or not word.isalpha()
            or not script.supported(style.script, word)
        ):
            continue
        widths = []
        for seed in range(10):
            _, paths, _ = script.render(
                style.script,
                word,
                style.spacing,
                seed,
                6,
                style.variation,
                flow=style.flow,
            )
            widths.append(np.ptp(np.concatenate(paths)[:, 0]))
        buckets[int(len(word) >= 6)].append(
            (cuts[-1] - cuts[0]) / (height * np.median(widths))
        )
    return [
        np.clip(np.median(bucket), 0.85, 1.15) if len(bucket) >= 8 else 1.0
        for bucket in buckets
    ]


def fit(sheets, widths=(1.0, 1.0)):
    rows = [r for s in sheets for r in s["rows"]]
    gaps = [g for s in sheets for g in s["gaps"]]
    pitch = [
        b[3] - a[3]
        for s in sheets
        for a, b in zip(s["rows"], s["rows"][1:])
        if 1.45 <= b[3] - a[3] <= 3.5
    ]
    samples = [
        [h for s in sheets for h in s["heights"]],
        *[[r[2] for r in rows if r[0] == kind] for kind in ("text", "number", "eq")],
        pitch,
        [d for s in sheets for d in s["drift"]],
        *[[g[2] for g in gaps if g[0] == kind] for kind in ("p", "s", "m")],
    ]
    values = []
    for group in samples:
        if len(group) < 4 or not np.isfinite(group).all():
            raise ValueError("Нужно хотя бы четыре измерения каждого типа.")
        lo, med, hi = np.percentile(group, [25, 50, 75])
        values.extend((med, (hi - lo) / 1.349))
    # Remove between-sheet variation and variation already produced by
    # scaling the entire line by the fitted x-height.
    for index, kind in enumerate(("p", "s", "m")):
        pages = [[g[2] for g in s["gaps"] if g[0] == kind] for s in sheets]
        deviations = [np.std(page) for page in pages if len(page) >= 4]
        if len(deviations) >= 3:
            j = 12 + 2 * index
            height_noise = values[j] * values[1] / values[0]
            within = np.median(deviations)
            values[j + 1] = min(
                values[j + 1], np.sqrt(max(0.0, within**2 - height_noise**2))
            )
    # Compare halves of the SAME page only. Small datasets shrink toward zero.
    changes = []
    for sheet in sheets:
        top, bottom = [], []
        for kind, position, space in sheet["gaps"]:
            if kind == "m":
                (top if position < 0.5 else bottom).append(space)
        if top and bottom:
            changes.append(np.median(bottom) - np.median(top))
    shift = 0.0
    if len(changes) >= 4 and abs(np.sign(changes).mean()) >= 0.75:
        shift = np.clip(
            np.median(changes) * len(changes) / (len(changes) + 5), -0.5, 0.5
        )
    result = torch.tensor([*values, shift, *widths], dtype=torch.float32)
    Rhythm.unpack(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("measurements", "adapter", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--words", type=Path)
    args = parser.parse_args()
    widths = (1.0, 1.0)
    if args.words:
        from app.styles import Style

        widths = width_factors(
            Style(args.adapter, "base"),
            json.loads(args.words.read_text(encoding="utf-8")),
        )
    state = torch.load(args.adapter, map_location="cpu", weights_only=True)
    state["rhythm"] = fit(
        json.loads(args.measurements.read_text(encoding="utf-8")), widths
    )
    print(Rhythm.unpack(state["rhythm"]))
    with args.output.open("xb") as f:
        torch.save(state, f)
