"""Secondary, author-balanced ablations across the three non-development panels."""

import json
import sys
from pathlib import Path

import numpy as np

from training.stylus_motion_study import panel
from training.stylus_warp_review import suspected


def combine(root):
    seen = set()
    rows = []
    for mode in ("test", "extra", "archive"):
        regular, personal = (
            json.loads((root / f"{prefix}{mode}-rows.json").read_text())
            for prefix in ("", "personal-")
        )
        for r, p in zip(regular, personal, strict=True):
            key = r["group"], r["word"]
            if key in seen or key[0] < 32:
                raise ValueError(f"Overlap in {mode}: {key}")
            if (
                any(r[k] != p[k] for k in ("group", "word", "j"))
                or r["scores"]["g20"] != p["scores"]["g20"]
            ):
                raise ValueError(f"Mismatched record {key}")
            seen.add(key)
            r["review"] = bool(r["flag"] or suspected(mode, r))
            r["scores"]["personal"] = p["scores"]["personal"]
            rows.append(r)
    return rows


def compare(rows):
    x = {name: panel(rows, name) for name in rows[0]["scores"]}
    n = len(x["g20"])
    sample = np.random.default_rng(11604).integers(n, size=(10000, n))
    out = {}
    for strength in (85, 40):
        for a, b in (
            ("small_aug", "small"),
            ("large_aug", "large"),
            ("large_aug", "small_aug"),
            ("small_aug", "g20"),
            ("personal", "small_aug"),
        ):
            if a == "personal" and strength == 85:
                continue
            key, ref = [
                k if k in {"personal", "g20"} else f"{k}_{strength}" for k in (a, b)
            ]
            u, v = x[key][:, -1], x[ref][:, -1]
            pct = 100 * (u[sample].mean(1) / v[sample].mean(1) - 1)
            out[f"{key} vs {ref}"] = dict(
                percent=100 * (u.mean() / v.mean() - 1),
                ci95=np.percentile(pct, [2.5, 97.5]).tolist(),
                closer=int((u < v).sum()),
            )
    return dict(words=len(rows), writers=n, comparisons=out)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = combine(root)
    result = compare(rows)
    result["unseen"] = compare([r for r in rows if r["unseen"]])
    result["reviewed"] = compare([r for r in rows if not r["review"]])
    (root / "paired.json").write_text(json.dumps(result, indent=2, allow_nan=False))
