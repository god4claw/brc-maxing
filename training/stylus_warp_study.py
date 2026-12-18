"""Evaluate calibrated residual deformations on locked G23b controls."""

import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from app import ink
from training.stylus_motion import Personal
from training.stylus_motion_study import summarize, compare
from training.stylus_continuity import assess
from training.stylus_warp import (
    encode_text,
    pack_path,
    Warp,
    apply,
    normalized,
    ARMS,
    SEEDS,
)
from training.stylus_warp_data import descriptor


def read(path):
    return json.loads(path.read_text())


def load(root, arm, seed):
    state = torch.load(
        root / "weights" / f"{arm}-{seed}.pt", map_location="cpu", weights_only=True
    )
    net = Warp(state["size"]).eval()
    net.load_state_dict(state["weights"])
    return net, state["mean"], state["std"]


@torch.inference_mode()
def infer(model, inputs):
    net, mean, std = model
    x, letters, features = map(lambda z: torch.from_numpy(np.asarray(z)), zip(*inputs))
    style = ((features - mean) / std).clamp(-4, 4)
    return net(normalized(x[:, :, :2]), x[:, :, 2], letters, style).numpy()


def table(rows):
    s = summarize(rows)
    for name, m in s["arms"].items():
        m["objective"] = float(
            np.array(m["relative"])[[13, 10, 9, 11, 12]] @ [1, 0.1, 0.05, 0.05, 0.05]
        )
    return s


def choose(summary):
    arms = summary["arms"]
    valid = [
        name
        for name, m in arms.items()
        if m["objective"] < -0.005
        and m["relative"][-1] <= 0
        and max(m["relative"][5:7]) <= 1.0e-8
    ]
    return min(valid, key=lambda k: arms[k]["objective"], default="g20")


def profiles(root, g22, g23, mode):
    prior = read(g22 / "prior.json")
    archive = mode == "archive"
    directory = root / "archive" if archive else g23 / ("polish-" + mode)
    rows = read(
        root / "archive-base.json" if archive else g23 / f"polish-{mode}-rows.json"
    )
    inputs = []
    bases = []
    previous = None
    for r in rows:
        i, j, w = r["group"], r["j"], r["word"]
        if (mode == "dev") != (i < 32):
            raise ValueError("Mixed author splits")
        if previous != i:
            with np.load(g22 / f"fit{i}.npz") as f:
                features = f["y"]
                person = Personal.from_stats((f["x"], features), prior)
            previous = i
        q = np.load(directory / f"{i}-{j}.npy")
        inputs.append((pack_path(q), encode_text(w), descriptor(person, features, w)))
        bases.append(q)
    return bases, inputs, rows


def evaluate(mode, root, g20, g22, g23):
    torch.set_num_threads(2)
    start = time.monotonic()
    selected = None if mode == "dev" else read(root / "choice.json")["selected"]
    bases, inputs, manifest = profiles(root, g22, g23, mode)
    folder = g22 / "extra" if mode == "extra" else g20
    # Inference using reference words and the generated ink only.
    predictions = {}
    for arm in ARMS:
        outputs = []
        for seed in SEEDS:
            model = load(root, arm, seed)
            values = np.concatenate(
                [infer(model, inputs[j : j + 64]) for j in range(0, len(inputs), 64)]
            )
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite prediction")
            outputs.append(values)
        predictions[arm] = np.stack(outputs)
    np.savez_compressed(root / f"{mode}-params.npz", **predictions)
    infer_seconds = time.monotonic() - start
    model = ink.pen_model()
    vocabulary = set()
    for path in (root / "inputs").glob("*.json"):
        vocabulary.update(read(path))
    flags = set((g22 / "flags").read_text().split())
    rows = []
    for idx, (r, q) in enumerate(zip(manifest, bases, strict=True)):
        i, j, w = r["group"], r["j"], r["word"]
        trials = {"control": q}
        for arm, values in predictions.items():
            for strength in [40, 85]:
                trials[f"{arm}_{strength}"] = apply(
                    q, values[:, idx].mean(0) * (strength / 100)
                )
        if mode == "dev":
            for arm, values in predictions.items():
                for k, seed in enumerate(SEEDS):
                    trials[f"{arm}_seed{seed}"] = apply(q, values[k, idx] * 0.85)
        accepted = assess(model, w, trials)
        accepted = {"g20": accepted.pop("control"), **accepted}
        metrics = {}
        with np.load(folder / "eval" / f"{i}.npz") as data:
            if data["words"][j] != w:
                raise ValueError("Unexpected target")
            target = data[f"t{j}"]
        for name, (line, c, b, ok) in accepted.items():
            metrics[name] = compare(line, target, w, c, b) if ok else metrics["g20"]
        if not np.allclose(metrics["g20"], r["scores"]["polish"], atol=1.0e-4):
            raise ValueError(
                f"G23b drift {mode} {i}.{j} {metrics['g20']} {r['scores']['polish']}"
            )
        rows.append(
            dict(
                group=i,
                j=j,
                size=r["size"],
                word=w,
                unseen=w not in vocabulary,
                flag=mode in {"dev", "test"} and f"{i}.{j}" in flags,
                scores=metrics,
                changed={
                    name: not np.array_equal(line, q)
                    for name, (line, *_) in accepted.items()
                },
            )
        )
        if idx % 50 == 49:
            print(idx + 1, round(time.monotonic() - start, 1), flush=True)
    if mode == "dev":
        seedrows = [
            dict(r, scores={k: v for k, v in r["scores"].items() if "_seed" not in k})
            for r in rows
        ]
        selected = choose(table(seedrows))
        (root / "choice.json").write_text(json.dumps(dict(selected=selected)))
    result = table(rows)
    result.update(
        seconds=time.monotonic() - start, infer_seconds=infer_seconds, selected=selected
    )
    if mode != "dev":
        for name, subset in [
            ("small", [r for r in rows if r["size"] < 64]),
            ("large", [r for r in rows if r["size"] >= 64]),
            ("unseen", [r for r in rows if r["unseen"]]),
            ("clean", [r for r in rows if not r["flag"]]),
        ]:
            if subset:
                result[name] = table(subset)
    for k, obj in [("rows", rows), ("summary", result)]:
        (root / f"{mode}-{k}.json").write_text(json.dumps(obj, allow_nan=False))
    for k, m in result["arms"].items():
        print(
            k,
            m["changed"],
            m["better"],
            np.round(np.array(m["relative"])[[13, 10, 9, 11, 12, 5, 6]] * 100, 2),
            round(m["objective"] * 100, 3),
        )
    print(mode, selected, result["seconds"])


if __name__ == "__main__":
    evaluate(sys.argv[1], *map(Path, sys.argv[2:]))
