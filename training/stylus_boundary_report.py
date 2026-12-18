"""Private English tablet research gallery and paired author statistics."""

import json
from pathlib import Path
import sys
import numpy as np
from training.stylus_motion_report import strokes
from training.stylus_motion_study import summarize
from training.stylus_warp_study import read


def pool_rows(groups):
    seen = set()
    rows = []
    for group in groups:
        for r in group:
            key = r["group"], r["word"]
            if key in seen or key[0] < 32:
                raise ValueError(f"Duplicated control or development row {key}")
            seen.add(key)
            rows.append(r)
    return rows


def summary(rows, key):
    result = summarize(rows)
    a = np.array([r["scores"]["g20"] for r in rows])
    b = np.array([r["scores"][key] for r in rows])
    if (b[:, 5:7] > a[:, 5:7]).any():
        raise ValueError("OCR regression")
    for title, diff in [
        ("count", b[:, 0] - a[:, 0]),
        ("joint", b[:, 1] * b[:, 2] - a[:, 1] * a[:, 2]),
    ]:
        result[title] = [
            int((diff < 0).sum()),
            int((diff == 0).sum()),
            int((diff > 0).sum()),
        ]
    result["exact_lifts"] = [int((z[:, 0] == 0).sum()) for z in (a, b)]
    for name, metrics in result["arms"].items():
        metrics["exact_lifts"] = sum(r["scores"][name][0] == 0 for r in rows)
    return result


def export(root, g20, g22):
    arm = read(root / "choice.json")["selected"]
    groups = {
        m: read(root / f"{m}-rows.json") for m in ("test", "extra", "archive", "dev")
    }
    held = pool_rows([groups[k] for k in ("test", "extra", "archive")])
    stats = {
        m: summary(rs, arm)
        for m, rs in {
            "held": held,
            **groups,
            "reviewed": [r for r in held if not r["flag"]],
            "unseen": [r for r in held if r["unseen"]],
            "short": [r for r in held if r["size"] < 64],
            "long": [r for r in held if r["size"] >= 64],
        }.items()
    }
    (root / "summary.json").write_text(json.dumps(stats, allow_nan=False))
    rows = []
    for r in held + groups["dev"]:
        i, j, w, m = r["group"], r["j"], r["word"], r["mode"]
        folder = g22 / "extra" if m == "extra" else g20
        with np.load(folder / "eval" / f"{i}.npz") as f:
            if w != f["words"][j]:
                raise ValueError("Bad label")
            ref = strokes(f[f"t{j}"])
        with np.load(root / m / f"{i}-{j}.npz") as f:
            old = strokes(f["g20"])
            variants = {}
            paths = []
            indices = {}
            a = r["scores"]["g20"]
            if abs(len(old) - len(ref)) != a[0]:
                raise ValueError("Incorrect base count")
            for name, b in r["scores"].items():
                if name == "g20":
                    continue
                q = f[name]
                index = None
                if r["changed"][name]:
                    token = q.tobytes()
                    if token not in indices:
                        indices[token] = len(paths)
                        paths.append(strokes(q))
                    index = indices[token]
                line = old if index is None else paths[index]
                if abs(len(line) - len(ref)) != b[0]:
                    raise ValueError("Incorrect lift count in gallery")
                variants[name] = dict(
                    index=index,
                    delta=float(np.sqrt((b[1] * b[2]) / (a[1] * a[2])) - 1),
                    diff=b[0] - a[0],
                )
        rows.append(
            dict(
                id=i,
                w=w,
                m=m,
                n=r["size"],
                flag=r["flag"],
                unseen=r["unseen"],
                ref=ref,
                old=old,
                variants=variants,
                paths=paths,
            )
        )
    report = dict(arm=arm, rows=rows, stats=stats)
    data = json.dumps(report, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    template = Path(__file__).with_name("stylus_boundary.html").read_text()
    (root / "report.html").write_text(template.replace("__REPORT__", data))
    for k, s in stats.items():
        a = s["arms"][arm]
        print(
            k,
            s["words"],
            s["writers"],
            s["exact_lifts"],
            s["count"],
            s["joint"],
            a["changed"],
            a["better"],
            np.round(100 * np.array(a["relative"])[[13, 0, 8, 10, 11]], 2),
            np.round(100 * np.array(a["ci"])[[13, 0, 8]], 2).tolist(),
        )


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
