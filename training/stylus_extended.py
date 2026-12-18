"""Combine independent word, real repeated recording, and input load curves."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from training.stylus_summary import METHODS, NAMES, paired, score


def read(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def entries(folder):
    result = []
    for row in read(folder / "prepare.jsonl"):
        i = row["group"]
        data = json.loads((folder / "scores" / f"{i}.json").read_text())
        assert len(result) == i and data.keys() == row["times"].keys()
        out = {}
        for k, r in data.items():
            n = int(k)
            item = out[k] = dict(
                words=min(n, row["unique"]),
                real=min(n, row.get("captures", row["unique"])),
                cpu=row["times"][k],
                gpu=float(np.mean(r["infer"])),
            )
            for method in METHODS:
                rr = r["rows"][method]
                assert len(rr) == 4
                item[method] = [score(rr), *np.mean(rr, 0).tolist()]
        result.append(out)
    return result


def group(items, control):
    return {
        m: dict(
            mean=np.mean([x[m] for x in items], 0).tolist(),
            diff=paired([x[m] for x in items], [x[m] for x in control]),
        )
        for m in METHODS
    }


def combine(root):
    summary = json.loads((root / "summary.json").read_text())
    brush = json.loads((root / "brush.json").read_text())
    scale = entries(root / "scale")
    pilot = entries(root / "pilot")
    cold = read(root / "scale" / "cold.jsonl")
    assert len(scale) == 94 and len(pilot) == 8 and len(cold) == 5
    test = [w for w in summary["writers"].values() if w["group"] >= 32]
    assert len(test) == 62
    for i, series in enumerate(scale):
        summary["writers"][str(i)]["stress"] = series
    large = {}
    for k in ["128", "256", "512", "1000"]:
        items = [x[k] for x in scale]
        selected = [w["stress"][k] for w in test]
        reference = [w["eval"][str(w["usable"])] for w in test]
        actual = [w for w in test if w["stress"][k]["real"] == int(k)]
        large[k] = dict(
            captures=sum(a["real"] == int(k) for a in items),
            unique=sum(a["words"] == int(k) for a in items),
            real_test=len(actual),
            max_real=max(a["real"] for a in items),
            cold=float(np.median([r["times"][k] for r in cold])),
            cached=float(np.median([a["cpu"] for a in items])),
            gpu=float(np.median([a["gpu"] for a in items])),
            test=group(selected, reference),
            real=group(
                [w["stress"][k] for w in actual],
                [w["eval"][str(w["usable"])] for w in actual],
            )
            if actual
            else None,
        )
    all_pilot = [x[str(max(map(int, x)))] for x in pilot]
    chart = {}
    for k in ["4", "8", "16", "32", "64", "128", "256", "full"]:
        items = all_pilot if k == "full" else [x[k] for x in pilot]
        chart[k] = dict(
            cpu=float(
                np.median(
                    [
                        sum(
                            x["cpu"]
                            for x in row.values()
                            if x["words"] <= item["words"]
                        )
                        for row, item in zip(pilot, items, strict=True)
                    ]
                )
            ),
            test=group(items, all_pilot),
        )
    summary.update(
        large=large,
        brush=brush,
        pilot=chart,
        pilot_sizes=[x["words"] for x in all_pilot],
        angles=json.loads((root / "corners-test.json").read_text()),
    )
    with (root / "extended.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "corpus",
                "author",
                "entries",
                "distinct_words",
                "distinct_recordings",
                "replayed",
                "method",
                "profile_s",
                "gpu_s_per_word",
                *NAMES,
            ]
        )
        for name, rows in [("DeepWriting-load", scale), ("BRUSH-incremental", pilot)]:
            for i, series in enumerate(rows):
                for k, v in series.items():
                    for mode in METHODS:
                        writer.writerow(
                            [
                                name,
                                i,
                                k,
                                v["words"],
                                v["real"],
                                int(k) - v["real"],
                                mode,
                                v["cpu"],
                                v["gpu"],
                                *v[mode],
                            ]
                        )
    (root / "extended.json").write_text(json.dumps(summary, allow_nan=False))
    page = Path(__file__).with_name("stylus_volume.html").read_text()
    (root / "report.html").write_text(
        page.replace("__DATA__", json.dumps(summary, allow_nan=False))
    )


if __name__ == "__main__":
    combine(Path(sys.argv[1]))
