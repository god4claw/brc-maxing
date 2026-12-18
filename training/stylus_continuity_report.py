"""Private offline comparison of G22c, G23 and exploratory G23b."""

import json
from pathlib import Path
import sys
import numpy as np
from training.stylus_motion_report import strokes


def read(path):
    return json.loads(path.read_text())


def export(root, g20, g22):
    flags = set((g22 / "flags").read_text().split())
    report = {"version": "G23"}
    for mode in ("dev", "test", "extra"):
        study = read(root / f"{mode}-summary.json")
        polish = read(root / f"polish-{mode}-summary.json")
        selected = study["selected"]
        rows = []
        for r, s in zip(
            read(root / f"{mode}-rows.json"),
            read(root / f"polish-{mode}-rows.json"),
            strict=True,
        ):
            i, j, w = r["group"], r["j"], r["word"]
            if (i, j, w) != (s["group"], s["j"], s["word"]):
                raise ValueError("Mixed comparison")
            folder = g22 / "extra" if mode == "extra" else g20
            with (
                np.load(folder / "eval" / f"{i}.npz") as f,
                np.load(root / mode / f"{i}-{j}.npz") as b,
            ):
                if f["words"][j] != w:
                    raise ValueError("Word mismatch")
                paths = dict(
                    real=strokes(f[f"t{j}"]),
                    hybrid=strokes(b["g20"]),
                    selected=strokes(b[selected]),
                    polish=strokes(np.load(root / ("polish-" + mode) / f"{i}-{j}.npy")),
                )
                linked = len(b[selected]) > len(b["g20"])
            values = {
                k: [(v[1] * v[2]) ** 0.5, v[9], v[10], v[11]]
                for k, v in s["scores"].items()
            }
            values["hybrid"] = values.pop("g20")
            rows.append(
                dict(
                    id=i,
                    j=j,
                    word=w,
                    n=r["size"],
                    paths=paths,
                    values=values,
                    linked=linked,
                    flag=mode != "extra" and f"{i}.{j}" in flags,
                )
            )
        report[mode] = dict(
            rows=rows,
            writers=study["writers"],
            stats=study["arms"][selected],
            polish=polish["arms"]["polish"],
            delta=polish["vs_selected"]["arms"]["polish"],
        )
    html = Path(__file__).with_name("stylus_motion.html").read_text()
    data = json.dumps(
        report, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "report.html").write_text(html.replace("__REPORT__", data))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
