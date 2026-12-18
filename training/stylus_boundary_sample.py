"""Generate an English tablet word via the frozen G25 profile and evaluator."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np

from app import joins, pen, styles
from training.stylus_candidates import pool
from training.stylus_volume import key
from training.stylus_score import expected, profile
from training.stylus_warp import encode_text
from training.stylus_continuity import options, assess
from training.stylus_steady import steady
from training.stylus_motion import guard
from training.stylus_warp import apply, pack_path
from training.stylus_warp_data import descriptor
from training.stylus_warp_study import infer
from training.stylus_boundary_study import Engine, read, references, POLICIES
from training.stylus_boundary_draw import candidates


def sample(root, g19, g20, g21, g22, g23, g24, i, word, arm=None):
    encode_text(word)
    arm = arm or read(root / "choice.json")["selected"]
    if arm not in set(POLICIES) | {"g20"} or not 0 <= i < 94:
        raise ValueError("Invalid arm or profile")
    if (
        read(g23 / "choice.json")["selected"] != "combined"
        or read(g24 / "choice.json")["selected"] != "small_aug_85"
    ):
        raise ValueError(
            "G25 requires the G23 combined and G24 small_aug_85 checkpoints"
        )
    engine = Engine(root, g20, g22, g23, g24)
    width = read(g19 / "width.json")["model"]
    refs = references(g19, i)
    with np.load(g22 / f"fit{i}.npz") as f:
        engine.profile(refs, f["x"], f["y"])
    with np.load(g19 / "local" / f"{i}.npz") as f:
        med, offset = profile(f, len(refs), width)
    pools = []
    with patch.object(joins, "network", return_value=None):
        for path in (g20 / "inputs" / f"{i}.pt", g21 / "weights" / f"{i}-64.pt"):
            style = styles.Style(path, "local-adapter")
            if style.count != len(refs):
                raise ValueError("Profile mismatch")
            writer = pen.Writer(style, 19301 + int(key(word)[:6], 16), 4)
            pools.append(pool(writer, word, expected(word, width) + offset, med[1]))
        pools.append(candidates(style, word, expected(word, width) + offset, med[1]))
    # Reuse the two G23 pools. Replaying a second call per profile would
    # duplicate eight draws before the wider search even begins.
    proposals = options(
        engine.pen,
        word,
        pools[:2],
        engine.stats,
        engine.state,
        engine.person,
        engine.fields,
    )
    prior = assess(engine.pen, word, proposals)["combined"][0]
    smooth = steady(prior, word, engine.smooth)
    prev = guard(engine.pen, word, {"control": prior, "smooth": smooth})["smooth"][0]
    inputs = [
        (
            pack_path(prev),
            encode_text(word),
            descriptor(engine.person, engine.features, word),
        )
    ]
    params = np.mean([infer(net, inputs)[0] for net in engine.models], axis=0)
    base = guard(
        engine.pen, word, {"control": prev, "base": apply(prev, params * 0.85)}
    )["base"][0]
    q, c, b, ok = engine.predict(word, base, pools, {arm})[arm]
    return dict(
        word=word,
        writer=i,
        arm=arm,
        control=base,
        trajectory=q,
        cer=float(c),
        retime=float(b),
        accepted=ok,
        changed=not np.array_equal(base, q),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "g19", "g20", "g21", "g22", "g23", "g24"):
        p.add_argument(name, type=Path)
    p.add_argument("writer", type=int)
    p.add_argument("word")
    p.add_argument("output", type=Path)
    p.add_argument("--arm", choices=sorted(POLICIES))
    a = p.parse_args()
    torch.set_num_threads(2)
    result = sample(
        a.root, a.g19, a.g20, a.g21, a.g22, a.g23, a.g24, a.writer, a.word, a.arm
    )
    with a.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})
