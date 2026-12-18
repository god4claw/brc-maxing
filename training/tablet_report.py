"""Summarize paired leave-one-word-out measurements with group-level intervals."""

import json
from pathlib import Path
import numpy as np


def summarize(rows):
    groups = sorted({r["group"] for r in rows})
    words = sorted({r["word"] for r in rows})
    pairs = {(r["group"], r["word"]): r["arms"] for r in rows}
    if not groups or len(pairs) != len(rows) or len(pairs) != len(groups) * len(words):
        raise ValueError("Incomplete or duplicated groups")
    boot = np.random.default_rng(108).integers(len(groups), size=(10000, len(groups)))

    def values(arm, key):
        return np.array([[pairs[g, w][arm][key] for w in words] for g in groups])

    report = {
        "groups": len(groups),
        "words": words,
        "fit_range": [min(r["fit"] for r in rows), max(r["fit"] for r in rows)],
    }
    for arm in ("real", "check", "four", "more", "letters"):
        result = dict(exact=int(values(arm, "correct").sum()))
        for key in ("turn", "outline"):
            a = values(arm, key)
            delta = (a - values("four", key)).mean(1)
            result[key] = dict(
                mean=float(a.mean()),
                wins=int((delta < 0).sum()),
                difference=float(delta.mean()),
                interval=np.quantile(delta[boot].mean(1), [0.025, 0.975]).tolist(),
            )
        report[arm] = result
    return report


if __name__ == "__main__":
    import sys

    with Path(sys.argv[1]).open() as f:
        print(
            json.dumps(
                summarize(list(map(json.loads, f))), ensure_ascii=False, indent=2
            )
        )
