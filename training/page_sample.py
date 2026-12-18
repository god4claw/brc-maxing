"""Bound the tracing workload before OCR, by page count and aspect ratio."""

from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict
import hashlib
import cv2
import numpy as np


def prepare(src, dest, limit):
    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    for path in sorted(src.glob("w*.npz")):
        pages = defaultdict(list)
        with np.load(path, allow_pickle=False) as data:
            for k in sorted(data.files):
                buf = data[k]
                h, w = cv2.imdecode(buf, 0).shape
                if 4 < w / h < 12:
                    pages[k.split("_")[0]].append((k, buf))
        chosen = {}
        for p in sorted(pages, key=lambda x: (-len(pages[x]), x))[:6]:
            for k, buf in sorted(pages[p], key=lambda t: hashlib.sha256(t[1]).digest())[
                :limit
            ]:
                chosen[k] = buf
        if chosen:
            np.savez(dest / path.name, **chosen)
            total += len(chosen)
    print(total, "candidates", flush=True)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=16)
    a = p.parse_args()
    prepare(a.src, a.dest, a.limit)
