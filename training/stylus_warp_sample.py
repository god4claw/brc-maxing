"""Generate one English word using the opt-in G24 research weights."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from app import ink
from training.stylus_continuity_sample import sample as generate_base
from training.stylus_motion import guard, Personal
from training.stylus_warp import encode_text, pack_path, apply, ARMS, SEEDS
from training.stylus_warp_data import descriptor
from training.stylus_warp_study import load, infer, read


def sample(g19, g20, g21, g22, g23, root, writer, word, arm=None):
    if arm is None:
        arm = read(root / "choice.json")["selected"]
    if arm not in {"personal", "g20"} | {f"{k}_{n}" for k in ARMS for n in (40, 85)}:
        raise ValueError("Invalid variant")
    base = generate_base(g19, g20, g21, g22, g23, writer, word, True)["trajectory"]
    if arm == "g20":
        line = base
    else:
        with np.load(g22 / f"fit{writer}.npz") as f:
            person = Personal.from_stats((f["x"], f["y"]), read(g22 / "prior.json"))
            condition = descriptor(person, f["y"], word)
        inputs = [(pack_path(base), encode_text(word), condition)]
        name, power = ("small_aug", "40") if arm == "personal" else arm.rsplit("_", 1)
        coef = np.mean(
            [infer(load(root, name, seed), inputs)[0] for seed in SEEDS], axis=0
        )
        if arm == "personal":
            coef = coef - np.load(root / "bias.npy")[writer]
        line = apply(base, coef * (float(power) / 100))
    trajectory, cer, retime, passed = guard(
        ink.pen_model(), word, {"base": base, "new": line}
    )["new"]
    return dict(
        word=word,
        writer=writer,
        arm=arm,
        trajectory=trajectory,
        control=base,
        cer=float(cer),
        retime=float(retime),
        changed=not np.array_equal(trajectory, base),
        accepted=passed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("g19", "g20", "g21", "g22", "g23", "root"):
        p.add_argument(name, type=Path)
    p.add_argument("writer", type=int)
    p.add_argument("word")
    p.add_argument("output", type=Path)
    p.add_argument("--arm")
    a = p.parse_args()
    torch.set_num_threads(2)
    result = sample(a.g19, a.g20, a.g21, a.g22, a.g23, a.root, a.writer, a.word, a.arm)
    with a.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print(
        json.dumps({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})
    )
