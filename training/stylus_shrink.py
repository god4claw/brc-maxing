"""Research follow-up: constrain the final update to a fraction of its learned norm."""

import argparse
from pathlib import Path
import shutil
import torch

MIX = (10, 20, 35)


def shrink(base, tuned, percent):
    if not 0 <= percent <= 100:
        raise ValueError("Percentage outside 0..100")
    if not all(
        torch.equal(base[k], tuned[k])
        for k in ("count", "semb", "orientation", "embedding")
    ):
        raise ValueError("Checkpoints belong to different profiles")
    state = dict(base)
    for k in ("keys", "delta"):
        if base[k].shape != tuned[k].shape or not torch.isfinite(tuned[k]).all():
            raise ValueError("Invalid conditioning")
        state[k] = torch.lerp(base[k], tuned[k], percent / 100.0)
    return state


def prepare(root, dest):
    weights = dest / "weights"
    weights.mkdir(exist_ok=True, parents=True)
    (dest / "inputs").mkdir(exist_ok=True)
    for i in range(94):
        base = torch.load(
            root / "refs" / f"{i}.pt", map_location="cpu", weights_only=True
        )
        tuned = torch.load(
            root / "weights" / f"{i}-1536.pt", map_location="cpu", weights_only=True
        )
        for k in MIX:
            torch.save(shrink(base, tuned, k), weights / f"{i}-{k}.pt")
        shutil.copyfile(root / "inputs" / f"{i}.json", dest / "inputs" / f"{i}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    prepare(a.root, a.dest)
