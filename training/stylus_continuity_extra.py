"""Generate the second, guard64 draw missing from the G22 extra panel."""

import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from app import joins, pen, styles
from training.stylus_candidates import pool
from training.stylus_volume import key


def draw(root, g21, g22):
    dest = root / "extra64"
    dest.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    start = time.monotonic()
    with patch.object(joins, "network", return_value=None):
        for path in sorted((g22 / "extra" / "inputs").glob("*.json")):
            cfg = json.loads(path.read_text())
            if not cfg["words"]:
                continue
            style = styles.Style(
                g21 / "weights" / f"{path.stem}-64.pt", "local-adapter"
            )
            for j, word in enumerate(cfg["words"]):
                out = dest / f"{path.stem}-{j}.npz"
                if out.exists():
                    continue
                writer = pen.Writer(style, 19301 + int(key(word)[:6], 16), 4)
                result = pool(writer, word, cfg["widths"][j], cfg["slant"])
                np.savez_compressed(out, **result)
            print(path.stem, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]))
