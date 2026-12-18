"""Generate G21 comparisons on the fixed G20 text and random streams."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

from app import ink, joins, pen, styles
from training.stylus_candidates import pool
from training.stylus_volume import key


def draw(root, steps, dev):
    torch.set_num_threads(2)
    ink.pen_model()
    dest = root / ("dev" if dev else "test")
    dest.mkdir(exist_ok=True)
    with patch.object(joins, "network", return_value=None):
        for step in steps:
            for i in range(32) if dev else range(32, 94):
                cfg = json.loads((root / "inputs" / f"{i}.json").read_text())
                words = cfg["words"]
                if len(words) <= 4:
                    continue
                st = styles.Style(root / "weights" / f"{i}-{step}.pt", "local-adapter")
                for j in range(4, min(7, len(words)) if dev else len(words)):
                    w = words[j]
                    path = dest / f"{i}-{j}-{step}.npz"
                    if path.exists():
                        continue
                    writer = pen.Writer(st, 19301 + int(key(w)[:6], 16), 4)
                    result = pool(writer, w, cfg["widths"][j], cfg["slant"])
                    np.savez_compressed(path, **result)
                print(step, i, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("steps", nargs="+", type=int)
    p.add_argument("--dev", action="store_true")
    a = p.parse_args()
    draw(a.root, a.steps, a.dev)
