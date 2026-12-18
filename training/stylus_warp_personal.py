"""Exploratory paired-augmentation calibration using only the writer's references."""

from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

from app import ink
from training.stylus_motion import guard, Personal
from training.stylus_motion_study import compare, summarize
from training.stylus_rank_study import references
from training.stylus_warp import encode_text, pack_path, normalized, apply, SEEDS
from training.stylus_warp_train import augment
from training.stylus_warp_study import read, load
from training.stylus_warp_data import descriptor


@torch.inference_mode()
def calibrate(models, refs, person, features):
    src = torch.from_numpy(np.stack([pack_path(q) for _, q in refs]))
    text = torch.tensor([encode_text(w) for w, _ in refs])
    style = torch.from_numpy(
        np.stack([descriptor(person, features, w) for w, _ in refs])
    )
    n = len(refs)
    x = normalized(src[:, :, :2])
    noise = torch.rand((n, 8), generator=torch.Generator().manual_seed(1381)) * 2 - 1
    variants = torch.cat([x, augment(x, noise), augment(x, -noise)])
    values = []
    for net, mean, std in models:
        inputs = (
            variants,
            src[:, :, 2].repeat(3, 1),
            text.repeat(3, 1),
            ((style - mean) / std).clamp(-4, 4).repeat(3, 1),
        )
        y = torch.cat(
            [net(*[z[i : i + 64] for z in inputs]) for i in range(0, n * 3, 64)]
        )
        values.append(y.reshape(3, n, 8).mean(0))
    return np.median(torch.stack(values).mean(0).numpy(), axis=0) * n / (n + 24)


def run(root, g19, g20, g22, g23):
    torch.set_num_threads(2)
    models = [load(root, "small_aug", s) for s in SEEDS]
    start = time.monotonic()
    prior = read(g22 / "prior.json")
    shifts = []
    for i in range(94):
        with np.load(g22 / f"fit{i}.npz") as f:
            person = Personal.from_stats((f["x"], f["y"]), prior)
            shifts.append(calibrate(models, references(g19, i), person, f["y"]))
    shifts = np.stack(shifts)
    np.save(root / "bias.npy", shifts)
    print("calibration", time.monotonic() - start, flush=True)
    model = ink.pen_model()
    for mode in ("dev", "test", "extra", "archive"):
        rows = read(root / f"{mode}-rows.json")
        with np.load(root / f"{mode}-params.npz") as f:
            params = f["small_aug"].mean(0)
        out = root / ("personal-" + mode)
        out.mkdir(exist_ok=True)
        for r, v in zip(rows, params, strict=True):
            i, j, w = r["group"], r["j"], r["word"]
            base = np.load(
                (root / "archive" if mode == "archive" else g23 / ("polish-" + mode))
                / f"{i}-{j}.npy"
            )
            test = apply(base, (v - shifts[i]) * 0.4)
            q, cer, retime, _ = guard(model, w, {"control": base, "personal": test})[
                "personal"
            ]
            with np.load(
                (g22 / "extra" if mode == "extra" else g20) / "eval" / f"{i}.npz"
            ) as f:
                scores = compare(q, f[f"t{j}"], w, cer, retime)
            r["scores"] = {
                k: r["scores"][k] for k in ("g20", "small_aug_85", "small_aug_40")
            }
            r["scores"]["personal"] = scores
            r["changed"]["personal"] = not np.array_equal(base, q)
            np.save(out / f"{i}-{j}.npy", q)
        result = summarize(rows)
        for name, obj in [("rows", rows), ("summary", result)]:
            (root / f"personal-{mode}-{name}.json").write_text(
                json.dumps(obj, allow_nan=False)
            )
        m = result["arms"]["personal"]
        print(
            mode,
            np.round(np.array(m["relative"])[[13, 10, 9, 11, 12, 5, 6]] * 100, 2),
            np.round(np.array(m["ci"][13]) * 100, 2),
            flush=True,
        )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
