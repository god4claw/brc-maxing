"""Evaluate the old and new selection rules with exactly the same raw diffusion output."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from app import ink, pen, transfer


def summary(rows, rules=("base", "motion")):
    """Bootstrap paired differences by author, keeping both prompts together."""
    rng = np.random.default_rng(42)
    out = {}
    for n in [1, 3]:
        r = [x for x in rows if x["refs"] == n]
        names = sorted({x["author"] for x in r})
        ids = rng.integers(len(names), size=(10000, len(names)))
        stats = {"writers": len(names), "phrases": len(r)}
        metrics = ["rank", "geometry", "cos", "cer", "top1"]
        if "direction" in r[0][rules[0]]:
            metrics.append("direction")
        for m in metrics:

            def data(k):
                return np.array(
                    [
                        np.mean(
                            [
                                x[k][m] if m != "top1" else int(x[k]["rank"] == 1)
                                for x in r
                                if x["author"] == name
                            ]
                        )
                        for name in names
                    ]
                )

            a, b = map(data, rules)
            stats[m] = dict(
                zip(
                    [*rules, "delta", "low95", "high95"],
                    np.round(
                        [
                            a.mean(),
                            b.mean(),
                            (b - a).mean(),
                            *np.percentile((b - a)[ids].mean(1), [2.5, 97.5]),
                        ],
                        5,
                    ).tolist(),
                )
            )
        out[n] = stats
    return out


@torch.inference_mode()
def compare(folders, output, choices):
    model = ink.pen_model()
    authors = []
    for root in folders:
        for f in sorted(root.glob("w*.npz")):
            with np.load(f) as d:
                rows = sorted((d[k] for k in d.files), key=lambda q: abs(len(q) - 485))
            if len(rows) < 6:
                continue
            gal = torch.stack([model._embed(q) for q in rows[3:8]]).mean(0)
            refs = [(q, model.read(q)) for q in rows[:3]]
            held = transfer.Profile([(q, "") for q in rows[3:8]])
            authors.append(
                (f.stem, refs, torch.nn.functional.normalize(gal, dim=0), held)
            )
    if len(authors) < 2 or len(set(a[0] for a in authors)) != len(authors):
        raise ValueError("Need distinct writers with six or more traces each")
    gallery = torch.stack([g for _, _, g, _ in authors])
    results = []
    samples = {}
    for i, (name, refs, _, held) in enumerate(authors):
        samples[name + "_ref"] = refs[0][0]
        for n in (3, 1):
            writer = pen.Writer(refs[:n], 804, 2)
            for j, text in enumerate(["Пусть дана матрица", "Тогда получим ответ"]):
                ref = dict(writer.code)
                ref["keys"] = writer.candidates[writer.profile.anchor(text)]["keys"]
                out = model.write(text, ref, attempts=2, seed=805 + j)
                row = dict(author=name, refs=n, prompt=j)
                for rule in choices:
                    q, err, *_ = writer.profile.choose(model, ref, out, text, rule=rule)
                    sims = gallery @ model._embed(q)
                    row[rule] = dict(
                        rank=int((sims > sims[i]).sum()) + 1,
                        cos=float(sims[i]),
                        cer=err,
                        direction=held.direction_distance(q),
                        geometry=held.distance(transfer.features(q)),
                    )
                    if j == 0:
                        samples[f"{name}_{n}_{rule}"] = q
                results.append(row)
        print(name, flush=True)
        output.with_suffix(".json").write_text(json.dumps(results, indent=2))
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary(results, choices), indent=2) + "\n"
    )
    np.savez_compressed(output.with_suffix(".npz"), **samples)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--directions", action="store_true")
    args = p.parse_args()
    compare(
        args.folders,
        args.output,
        ["motion", "directions"] if args.directions else ["base", "motion"],
    )
