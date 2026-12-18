"""Generate additional English tablet candidates without access to target ink."""

import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from app import joins, pen, styles
from training.stylus_candidates import pool
from training.stylus_volume import key


def prepare(root, g20, g21, g22, g24):
    dest = root / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    by_writer = {}
    seen = set()
    for mode in ("dev", "test", "extra", "archive"):
        src = g22 / "extra" if mode == "extra" else g20
        for row in json.loads((g24 / f"{mode}-rows.json").read_text()):
            i, j, w = row["group"], row["j"], row["word"]
            if (i, w) in seen or (i < 32) != (mode == "dev"):
                raise ValueError("Invalid group or repeated word")
            seen.add((i, w))
            cfg = json.loads((src / "inputs" / f"{i}.json").read_text())
            if w != cfg["words"][j]:
                raise ValueError("Mismatched word")
            by_writer.setdefault(i, []).append(
                [mode, j, w, cfg["widths"][j], cfg["slant"]]
            )
    for i, words in by_writer.items():
        (dest / f"{i}.json").write_text(json.dumps(words))
        shutil.copyfile(g21 / "weights" / f"{i}-64.pt", dest / f"{i}.pt")
    print(len(by_writer), len(seen))


def candidates(style, word, width, slant):
    writer = pen.Writer(style, 251107 + int(key(word)[:6], 16), 12)
    result = pool(writer, word, width, slant)
    if len(result["lines"]) != 24 or not np.isfinite(result["lines"]).all():
        raise ValueError("Invalid batch")
    return result


@torch.no_grad()
def draw(root):
    torch.set_num_threads(2)
    started = time.monotonic()
    dest = root / "draws"
    dest.mkdir(exist_ok=True)
    total = 0
    with patch.object(joins, "network", return_value=None):
        for path in sorted((root / "inputs").glob("*.json"), key=lambda p: int(p.stem)):
            style = styles.Style(path.with_suffix(".pt"), "local-adapter")
            for mode, j, w, width, slant in json.loads(path.read_text()):
                out = dest / f"{mode}-{path.stem}-{j}.npz"
                if out.exists():
                    continue
                batch = candidates(style, w, width, slant)
                with out.with_suffix(".tmp").open("wb") as file:
                    np.savez_compressed(file, word=w, **batch)
                out.with_suffix(".tmp").replace(out)
                total += 1
            print(path.stem, total, round(time.monotonic() - started, 2), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "draw": draw}[sys.argv[1]](*map(Path, sys.argv[2:]))
