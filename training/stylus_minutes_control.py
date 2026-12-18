"""Reproduce the second G20 draw with independent noise and identical profiles."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import os

from training import stylus_minutes_draw as sampler
from training.stylus_minutes_study import main


def repeat(root, prior, rank):
    dst = root / "repeat"
    (dst / "weights").mkdir(mode=0o700, parents=True, exist_ok=False)
    (dst / "inputs").symlink_to((root / "inputs").resolve(), target_is_directory=True)
    for i in range(94):
        os.link(root / "refs" / f"{i}.pt", dst / "weights" / f"{i}-0.pt")
    (dst / "chosen.json").write_text(json.dumps({"step": 0}))
    original = sampler.pen.Writer

    def independent(style, seed, count):
        return original(style, seed + 104729, count)

    with patch.object(sampler.pen, "Writer", independent):
        sampler.draw(dst, [0], False)
    main(dst, prior, rank, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "rank"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    repeat(a.root, a.prior, a.rank)
