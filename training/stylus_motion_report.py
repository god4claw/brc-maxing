"""Private offline comparison of original, G20, G21 and G22 trajectories."""

from pathlib import Path
import json
import sys
import numpy as np


def strokes(q):
    xy = q[:, :2].cumsum(0)
    xy -= xy.min(0)
    scale = min(640 / max(1e-6, np.ptp(xy[:, 0])), 176 / max(1e-6, np.ptp(xy[:, 1])))
    xy = xy * scale
    xy += np.array([336, 104]) - xy.max(0) / 2
    pts = np.round(xy, 1).tolist()
    split = np.flatnonzero(q[:-1, 2] > 0.5) + 1
    return [pts[a:b] for a, b in zip([0, *split], [*split, len(q)], strict=True)]


def export(root, g20):
    report = {}
    flags = set((root / "flags").read_text().split())
    for name in ["test", "extra", "dev"]:
        data = json.loads((root / f"{name}-rows.json").read_text())
        study = json.loads((root / f"{name}-summary.json").read_text())
        fine = json.loads((root / f"steady-{name}-rows.json").read_text())
        hybrid = (
            json.loads((root / f"hybrid-{name}-rows.json").read_text())
            if name != "extra"
            else [None] * len(data)
        )
        rows = []
        for r, s, h in zip(data, fine, hybrid, strict=True):
            i, j = r["group"], r["j"]
            assert (i, j) == (s["group"], s["j"])
            with (
                np.load(
                    (root / "extra" if name == "extra" else g20) / "eval" / f"{i}.npz"
                ) as raw,
                np.load(root / name / f"{i}-{j}.npz") as b,
            ):
                seq = dict(
                    real=raw[f"t{j}"],
                    g20=b["g20"],
                    full=b["full"],
                    steady=np.load(root / ("steady-" + name) / f"{i}-{j}.npy"),
                )
                if "g21" in b:
                    seq["g21"] = b["g21"]
                    assert (i, j, r["word"]) == (h["group"], h["j"], h["word"])
                    seq["hybrid"] = np.load(root / ("hybrid-" + name) / f"{i}-{j}.npy")
                    r["scores"]["hybrid"] = h["scores"]["hybrid"]
                else:
                    seq["global_only"] = b["global_only"]
            r["scores"]["steady"] = s["scores"]["steady"]
            values = {
                k: [(v[1] * v[2]) ** 0.5, v[9], v[10], v[11]]
                for k, v in r["scores"].items()
                if k in seq
            }
            rows.append(
                dict(
                    id=i,
                    word=r["word"],
                    n=r["size"],
                    j=j,
                    flag=name != "extra" and f"{i}.{j}" in flags,
                    paths={k: strokes(x) for k, x in seq.items()},
                    values=values,
                )
            )
        report[name] = dict(
            rows=rows, writers=study["writers"], stats=study["arms"]["full"]
        )
    html = Path(__file__).with_name("stylus_motion.html").read_text()
    (root / "report.html").write_text(
        html.replace(
            "__REPORT__",
            json.dumps(
                report, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ).replace("<", r"\u003c"),
        )
    )


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
