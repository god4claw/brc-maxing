"""Aggregate by writer, never by number of recordings or variant draws."""

import csv
import json
import sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict
import numpy as np
import torch

from training.stylus_volume import SIZES
from training.stylus_score import corrections, profile, metrics, score

NAMES = ["score", "contour", "turn", "width", "exact", "cer", "shape", "fallback"]
METHODS = ["base", "personal", "g18", "population"]


def plateau(points):
    """Require every larger tested prefix to also pass against the full reference."""
    best = None
    for n, (s, e) in reversed(points[:-1]):
        total, exact = points[-1][1]
        if s > 1.05 * total or e < exact:
            break
        best = n
    return best


def paired(left, right):
    x, y = np.array(left), np.array(right)
    idx = np.random.default_rng(945).integers(0, len(x), (10000, len(x)))

    def diff(a, b):
        d = a - b
        d[..., 0] = a[..., 0] / b[..., 0] - 1
        return d

    delta = diff(x.mean(0), y.mean(0))
    lo, hi = np.percentile(diff(x[idx].mean(1), y[idx].mean(1)), [2.5, 97.5], axis=0)
    return dict(
        count=len(x),
        estimate=delta.tolist(),
        low=lo.tolist(),
        high=hi.tolist(),
        wins=int(sum(x[:, 0] < y[:, 0])),
        passes=bool(hi[0] <= 0.05 and lo[4] >= -0.03),
    )


def load(root):
    meta = {
        r["group"]: r
        for r in map(json.loads, (root / "prepare.jsonl").read_text().splitlines())
    }
    for entry in map(json.loads, (root / "lora.jsonl").read_text().splitlines()):
        meta[entry["group"]]["times"].update(entry["times"])
    assert (
        sorted(meta) == list(range(94)) and sum(m["docs"] for m in meta.values()) == 726
    )
    for i, m in meta.items():
        raw = json.loads((root / "scores" / f"{i}.json").read_text())
        assert raw.keys() == m["times"].keys()
        m["eval"] = {}
        with np.load(root / "local" / f"{i}.npz") as data:
            for arm, v in raw.items():
                n = 16 if arm == "lora" else int(arm)
                item = m["eval"][arm] = dict(
                    pages=len(set(data["pages"][:n])),
                    cpu=m["times"][arm],
                    cal=v["profile"],
                    gpu=v["infer"],
                )
                for method in METHODS:
                    rows = v["rows"][method]
                    assert len(rows) == 4 and np.isfinite(rows).all()
                    item[method] = [score(rows), *np.mean(rows, 0).tolist()]
        m["min"] = {
            method: plateau(
                [
                    (int(k), (a[method][0], a[method][4]))
                    for k, a in m["eval"].items()
                    if k != "lora"
                ]
            )
            for method in METHODS
        }
    return meta


def arm(m, k):
    return m["eval"][str(m["usable"] if k == "all" else k)]


def compare(group, k, mode, ref="all", control=None):
    return paired(
        [arm(m, k)[mode] for m in group], [arm(m, ref)[control or mode] for m in group]
    )


def summarize(meta):
    test = [m for i, m in meta.items() if i >= 32 and m["hold"] is not None]
    fixed = [m for m in test if m["usable"] >= 64]
    curves = {}
    for k in [*SIZES, "all", "lora"]:
        eligible = [m for m in meta.values() if k == "all" or str(k) in m["eval"]]
        f = [m for m in fixed if k == "all" or str(k) in m["eval"]]
        cohort = [m for m in test if k == "all" or str(k) in m["eval"]]
        pairs = [m for m in cohort if k == "lora" or k == "all" or m["usable"] > k]
        items = [arm(m, k) for m in eligible]
        row = curves[str(k)] = dict(
            total=len(items),
            fixed=len(f),
            test=len(cohort),
            timing={
                t: np.percentile([a[t] for a in items], [50, 90]).tolist()
                for t in ["cpu", "cal", "gpu", "pages"]
            },
        )
        for method in METHODS:
            row[method] = dict(
                mean=np.mean([arm(m, k)[method] for m in f], axis=0).tolist(),
                test=np.mean([arm(m, k)[method] for m in cohort], axis=0).tolist(),
                vs_all=compare(pairs, k, method),
                vs_base=compare(cohort, k, method, k, "base"),
                vs_old=compare(cohort, k, method, k, "g18"),
                vs_pop=compare(cohort, k, method, k, "population"),
            )
            if k == "lora":
                row[method]["vs_prompt"] = compare(cohort, k, method, 16)
    return curves


def attribution(root, meta, control):
    """Same text, same seed. Does swapping two writers improve their joint match?"""
    config = json.loads((root / "width.json").read_text())
    old = json.loads(control.read_text())
    cache = defaultdict(list)
    for i, m in meta.items():
        if i < 32 or m["hold"] is None or m["usable"] < 64:
            continue
        scores = json.loads((root / "scores" / f"{i}.json").read_text())
        with np.load(root / "local" / f"{i}.npz") as data:
            for k in ["4", "8", "16", "32", "64", "all", "lora"]:
                key = str(m["usable"]) if k == "all" else k
                person = profile(data, 16 if k == "lora" else int(key), config["model"])
                with np.load(root / "pred" / f"{i}-{key}.npz") as pred:
                    for j, w in enumerate(data["targets"]):
                        original = pred[f"q{j}"]
                        a = config["weight"]
                        qs = corrections(original, w, person, config["model"], old, [a])
                        for name, tag in [("base", "base"), ("personal", a)]:
                            row = scores[key]["rows"][name][j]
                            q = original if row[-1] else qs[tag]
                            cache[k, name, str(w)].append((i, data[f"t{j}"], q))
    summary = defaultdict(dict)
    for (k, name, w), samples in cache.items():
        if len(samples) < 2:
            continue
        costs = np.array(
            [[metrics(q, t, w, 0)[:2] for _, t, _ in samples] for _, _, q in samples]
        )
        costs = np.sqrt(costs.prod(2))
        d = summary[k].setdefault(name, dict(words=0, pairs=0, wins=0, macro=[]))
        hits = []
        for i, j in combinations(range(len(samples)), 2):
            margin = costs[i, j] + costs[j, i] - costs[i, i] - costs[j, j]
            hits.append(float(margin > 1e-8) + 0.5 * float(abs(margin) <= 1e-8))
        d["pairs"] += len(hits)
        d["wins"] += sum(hits)
        d["words"] += 1
        d["macro"].append(float(np.mean(hits)))
    for row in summary.values():
        for d in row.values():
            d["macro"] = float(np.mean(d["macro"]))
    return summary


def export(root, meta):
    with (root / "writers.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "writer",
                "split",
                "docs",
                "tokens",
                "unique_fit",
                "hold_page_1based",
                "method",
                "words",
                "full",
                "fit_docs",
                "cpu_s",
                "calibration_s",
                "gpu_s_per_word",
                *NAMES,
                "plateau",
            ]
        )
        for i, m in meta.items():
            for k, a in m["eval"].items():
                for mode in METHODS:
                    writer.writerow(
                        [
                            i,
                            "within"
                            if m["hold"] is None
                            else "test"
                            if i >= 32
                            else "dev",
                            m["docs"],
                            m["tokens"],
                            m["usable"],
                            m["hold"] + 1 if m["hold"] is not None else "",
                            mode + ("_lora" if k == "lora" else ""),
                            16 if k == "lora" else k,
                            k == str(m["usable"]),
                            a["pages"],
                            a["cpu"],
                            a["cal"],
                            np.mean(a["gpu"]),
                            *a[mode],
                            m["min"][mode],
                        ]
                    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = Path(sys.argv[1])
    meta = load(root)
    report = dict(
        metrics=NAMES,
        curves=summarize(meta),
        swaps=attribution(root, meta, Path(sys.argv[2])),
        writers=meta,
    )
    (root / "summary.json").write_text(json.dumps(report, allow_nan=False))
    export(root, meta)
    template = Path(__file__).with_name("stylus_volume.html").read_text()
    (root / "report.html").write_text(
        template.replace("__DATA__", json.dumps(report, allow_nan=False))
    )
