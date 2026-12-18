"""Generate G20 pairs from development profiles, without any evaluation ink."""

from pathlib import Path
import json
import shutil
import sys
import time
from unittest.mock import patch
import numpy as np
import torch

from app import joins, pen, styles
from training.stylus_volume import key


def prepare(root, g19, g20):
    dest = root / "inputs"
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    for i in range(32):
        with np.load(g19 / "local" / f"{i}.npz") as f:
            available = f["words"].tolist()
        targets = set(json.loads((g20 / "inputs" / f"{i}.json").read_text())["words"])
        if targets.intersection(available):
            raise ValueError("Reference and evaluation vocabulary overlap")
        words = sorted(available, key=lambda w: key(f"pair24/{i}/{w}"))[:36]
        total += len(words)
        (dest / f"{i}.json").write_text(json.dumps(words))
        shutil.copyfile(g20 / "inputs" / f"{i}.pt", dest / f"{i}.pt")
    print(total)


@torch.no_grad()
def draw(root):
    torch.set_num_threads(2)
    start = time.monotonic()
    dest = root / "pairs"
    dest.mkdir(exist_ok=True)
    with patch.object(joins, "network", return_value=None):
        for i in range(32):
            path = dest / f"{i}.npz"
            if path.exists():
                continue
            base = root / "inputs"
            style = styles.Style(base / f"{i}.pt", "local-adapter")
            words = json.loads((base / f"{i}.json").read_text())
            pack = {}
            for j, word in enumerate(words):
                seed = 19301 + int(key(word)[:6], 16)
                q, cer, out = pen.Writer(style, seed, 4).sample(word)
                pack[f"x{j}"] = q
                pack[f"c{j}"] = float(cer)
                pack[f"p{j}"] = np.stack(out["lines"])
            with path.with_suffix(".tmp").open("wb") as file:
                np.savez_compressed(file, words=words, **pack)
            path.with_suffix(".tmp").replace(path)
            print(i, len(words), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "draw": draw}[sys.argv[1]](*map(Path, sys.argv[2:]))
