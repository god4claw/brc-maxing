"""Audit OCR disagreements on fixed G20 trajectories without changing the selections."""

import argparse
import json
from pathlib import Path
import re
import numpy as np
import torch

from app import ink, legibility


def classify(word, read):
    if read == word:
        return "exact"
    if re.fullmatch("[a-z]{3,10}", word) and read.strip("$") == word:
        return "edge"
    return "review"


def audit(root, study):
    torch.set_num_threads(3)
    model = ink.pen_model()
    out = []
    for r in json.loads((study / "test-rows.json").read_text()):
        i, j = r["group"], r["j"]
        with np.load(root / "pool" / f"{i}-{j}.npz") as f:
            line = f["lines"][r["picks"]["g20"]]
        with np.load(root / "eval" / f"{i}.npz") as f:
            target = f[f"t{j}"]
            word = str(f["words"][j])
        out.append(
            dict(
                i=i,
                j=j,
                word=word,
                real=model.read(target),
                gen=model.read(line),
                retime=model.read(legibility.retime(line)),
                old=r["metrics"]["g20"][4],
            )
        )
    (study / "ocr.json").write_text(json.dumps(out, allow_nan=False))


def attach(root, study):
    data = json.loads((study / "ocr.json").read_text())
    indexed = {(r["i"], r["j"]): r for r in data}
    if len(indexed) != len(data):
        raise ValueError("Duplicate sample id")
    for r in data:
        if bool(r["old"]) != (r["word"] == r["gen"]):
            raise ValueError("Inconsistent frozen OCR result")
        r["kind"] = classify(r["word"], r["gen"])
    if (study / "read.txt").exists():
        pairs = json.loads((study / "blind.json").read_text())
        for pair, guess in zip(
            pairs, (study / "read.txt").read_text().split(), strict=True
        ):
            r = indexed[tuple(pair)]
            if "guess" in r:
                raise ValueError("Duplicate blind sample")
            r["guess"] = guess
    stats = {k: sum(r["kind"] == k for r in data) for k in ("exact", "edge", "review")}
    stats["real_exact"] = sum(r["real"] == r["word"] for r in data)
    stats["blind"] = {
        k: [
            sum(r["word"] == r.get("guess") and r["kind"] == k for r in data),
            sum("guess" in r and r["kind"] == k for r in data),
        ]
        for k in ("exact", "edge", "review")
    }
    (study / "read-audit.json").write_text(json.dumps(stats))
    (root / "recognition.json").write_text(json.dumps(data))
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("g20", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--cached", action="store_true")
    args = p.parse_args()
    if not args.cached:
        audit(args.g20, args.study)
    attach(args.g20, args.study)
