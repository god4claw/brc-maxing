"""Cross-page style metrics. Bootstrap is conditional on the fixed gallery."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np


def unit(x):
    return x / np.linalg.norm(x)


def diversity(records):
    """Mean distance between groups at fixed word/seed, or across gallery pages."""
    h = np.sqrt(np.array([r["signature"] for r in records]))
    dist = np.linalg.norm(h[:, None] - h[None, :], axis=-1) / np.sqrt(2)
    return float(dist[np.triu_indices(len(h), k=1)].mean())


def evaluate(items):
    refs = {r["reference"]: r for r in items if "reference" in r}
    if len(refs) < 2:
        raise ValueError("Too few reference groups")
    names = list(refs)
    paired = names[0].startswith("w_")

    def score(query, group, index=None):
        def reference(ref):
            return ref["bank"] if index is None else [ref["bank"][index]]

        def average(ref, k):
            return np.mean([r[k] for r in reference(ref)], 0)

        refv = np.array([unit(average(ref, "emb")) for ref in refs.values()])
        hist = np.sqrt([average(ref, "signature") for ref in refs.values()])
        cos = refv @ query["emb"]
        gap = np.linalg.norm(hist - np.sqrt(query["signature"]), axis=1) / np.sqrt(2)
        i = names.index(group)
        return dict(
            margin=cos[i] - np.delete(cos, i).mean(),
            cosine=cos[i],
            top1=float(cos.argmax() == i),
            turn_margin=np.delete(gap, i).mean() - gap[i],
            turn_error=gap[i],
            turn_top1=float(gap.argmin() == i),
        )

    real = [score(x, g) for g, r in refs.items() for x in r["real"]]

    def mean(rows):
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    out = dict(
        groups=len(names),
        skips=len({a["skip"] for a in items if "skip" in a}),
        real=mean(real),
        methods={},
    )
    if paired:
        out["gallery_diversity"] = float(
            np.mean(
                [
                    diversity([r["bank"][j] for r in refs.values()])
                    for j in range(len(refs[names[0]]["bank"]))
                ]
            )
        )
    table = {}
    targets = {}
    for row in items:
        if "method" not in row:
            continue
        key = (row["group"], row["seed"])
        values = table.setdefault(row["method"], {})
        labels = [v["word"] for v in row["values"]]
        if key in values or labels != targets.setdefault(key, labels) or not labels:
            raise ValueError("Duplicate or mismatched predictions")
        values[key] = row
    seeds = sorted({s for _, s in targets})
    for method, rows in table.items():
        stats = []
        if set(rows) != {(g, s) for g in names for s in seeds}:
            raise ValueError("Unpaired predictions")
        for group in names:
            data = []
            for seed in seeds:
                item = rows[group, seed]
                for j, q in enumerate(item["values"]):
                    current = score(q, group, j if paired else None)
                    current.update(
                        exact=float(q["cer"] == 0),
                        cer=q["cer"],
                        seconds=q["seconds"],
                        extra=item["extra"],
                    )
                    if paired:
                        current["outline"] = q["outline"]
                    data.append(current)
            stats.append(mean(data))
        out["methods"][method] = dict(mean=mean(stats), groups=dict(zip(names, stats)))
        out["methods"][method]["diversity"] = float(
            np.mean(
                [
                    diversity([rows[g, s]["values"][j] for g in names])
                    for s in seeds
                    for j in range(len(rows[names[0], s]["values"]))
                ]
            )
        )
        outcomes = [r for row in rows.values() for r in row["values"]]
        out["methods"][method]["reads"] = dict(
            total=len(outcomes),
            first=sum(r.get("original", r["cer"]) == 0 for r in outcomes),
            final=sum(r["cer"] == 0 for r in outcomes),
        )
    return out


def changes(out, base="prompt"):
    methods = out["methods"]
    control = methods[base]["groups"]
    sample = np.random.default_rng(16).integers(
        len(control), size=(10000, len(control))
    )
    for method, entry in methods.items():
        if method == base:
            continue
        delta = {}
        for metric in entry["mean"]:
            d = np.array(
                [entry["groups"][k][metric] - v[metric] for k, v in control.items()]
            )
            delta[metric] = dict(
                change=float(d.mean()),
                positive=int((d > 0).sum()),
                interval=np.percentile(d[sample].mean(axis=1), [2.5, 97.5]).tolist(),
            )
        entry["delta"] = delta
    return out


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    items = [
        json.loads(line) for path in args.logs for line in path.read_text().splitlines()
    ]
    result = changes(evaluate(items))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        result["groups"],
        result["skips"],
        "real",
        {k: round(v, 4) for k, v in result["real"].items()},
    )
    for m, report in result["methods"].items():
        print(m, " ".join(f"{k}={v:.4f}" for k, v in report["mean"].items()))
