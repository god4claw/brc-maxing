"""Summarize paired public_cuda logs, treating a whole recording group as one unit."""

import argparse
import json
from pathlib import Path
import numpy as np


def unit(vectors):
    v = np.mean(vectors, axis=0)
    return v / max(np.linalg.norm(v), 1e-8)


def summarize(records):
    refs = {row["reference"]: row for row in records if "reference" in row}
    groups = list(refs)
    if len(groups) < 2:
        raise ValueError("Need at least two reference groups")
    items = {}
    for row in records:
        if "method" not in row:
            continue
        key = (row["group"], row["seed"])
        bucket = items.setdefault(row["method"], {})
        if key in bucket:
            raise ValueError("Duplicate group and seed")
        bucket[key] = row["values"]
    keys = set(next(iter(items.values())))
    seeds = {seed for _, seed in keys}
    if keys != {(group, seed) for group in groups for seed in seeds}:
        raise ValueError("Partial group")
    result = dict(
        groups=len(groups), skipped=sum("skip" in a for a in records), methods={}
    )
    labels = None
    for method, rows in items.items():
        targets = {k: [v["word"] for v in values] for k, values in rows.items()}
        if set(rows) != keys or (labels is not None and labels != targets):
            raise ValueError("Unpaired predictions")
        labels = targets
        metrics = []
        for i, group in enumerate(groups):
            group_scores = []
            for seed in sorted(seeds):
                for j, v in enumerate(rows[group, seed]):
                    # RHT compares exactly the same word. HWR has different text on another page.
                    bank = np.array(
                        [
                            unit([r["vectors"][j]] if "outline" in v else r["vectors"])
                            for r in refs.values()
                        ]
                    )
                    scores = bank @ np.asarray(v["emb"])
                    group_scores.append(
                        [
                            v["cer"],
                            v["cer"] == 0,
                            scores[i],
                            scores[i] - np.delete(scores, i).mean(),
                            scores.argmax() == i,
                            v["seconds"],
                        ]
                    )
            metrics.append(np.mean(group_scores, axis=0))
        values = np.array(metrics)
        result["methods"][method] = dict(
            zip(
                ("mean_word_cer", "exact", "cosine", "margin", "top1", "seconds"),
                values.mean(axis=0).tolist(),
            )
        )
        result["methods"][method]["by_group"] = dict(zip(groups, values[:, 3].tolist()))
        outlines = [v["outline"] for vs in rows.values() for v in vs if "outline" in v]
        if outlines:
            result["methods"][method]["outline"] = float(np.mean(outlines))
    return result


def compare(result, trial, base):
    def margins(name):
        return np.array(list(result["methods"][name]["by_group"].values()))

    diff = margins(trial) - margins(base)
    sample = np.random.default_rng(614).choice(diff, (10000, len(diff))).mean(axis=1)
    return dict(
        delta=float(diff.mean()),
        wins=int((diff > 0).sum()),
        ci95=np.quantile(sample, [0.025, 0.975]).tolist(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--compare", nargs=2, metavar=("TRIAL", "BASE"))
    args = p.parse_args()
    result = summarize(
        [
            json.loads(line)
            for path in args.logs
            for line in path.read_text().splitlines()
        ]
    )
    if args.compare:
        result["margin_change"] = compare(result, *args.compare)
    print(json.dumps(result, indent=2, allow_nan=False))
