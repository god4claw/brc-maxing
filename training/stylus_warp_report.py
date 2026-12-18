"""Private, network-free comparison of the G24 model-size and augmentation arms."""

import json
from pathlib import Path
import sys
import numpy as np
import torch

from training.stylus_motion_report import strokes
from training.stylus_warp import ARMS, apply, normalized
from training.stylus_warp_train import augment
from training.stylus_warp_study import read
from training.stylus_warp_review import suspected


def materialize(q, params, row, idx, arm):
    if arm == "g20" or not row["changed"][arm]:
        return q
    name, amount = arm.rsplit("_", 1)
    return apply(q, params[name][:, idx].mean(0) * (int(amount) / 100))


def augmentation_examples(root, g19):
    rng = np.random.default_rng(413)
    examples = []
    for i in [3, 6, 9, 13, 16, 19, 21, 24]:
        w = read(root / "inputs" / f"{i}.json")[1]
        with np.load(g19 / "local" / f"{i}.npz") as f:
            q = f[f"r{f['words'].tolist().index(w)}"]
        # Show the same field on full traces rather than training subsamples.
        xy = torch.from_numpy(q[:, :2].cumsum(0))[None]
        points = augment(
            normalized(xy).expand(2, -1, -1),
            torch.tensor(rng.uniform(-1, 1, (2, 8)), dtype=xy.dtype),
        )
        paths = [strokes(q)]
        for p in points:
            copy = q.copy()
            copy[1:, :2] = p.diff(dim=0).numpy()
            paths.append(strokes(copy))
        examples.append(dict(id=i, word=w, paths=paths))
    return examples


def export(root, g19, g20, g22, g23):
    torch.set_num_threads(2)
    selected = read(root / "choice.json")["selected"]
    report = dict(
        selected=selected,
        arms=ARMS,
        panels={},
        examples=augmentation_examples(root, g19),
    )
    for mode in ("test", "extra", "archive", "dev"):
        data = read(root / f"{mode}-rows.json")
        summary = read(root / f"{mode}-summary.json")
        personal = read(root / f"personal-{mode}-rows.json")
        personal_stats = read(root / f"personal-{mode}-summary.json")["arms"][
            "personal"
        ]
        folder = g22 / "extra" if mode == "extra" else g20
        src = root / "archive" if mode == "archive" else g23 / ("polish-" + mode)
        with np.load(root / f"{mode}-params.npz") as f:
            params = dict(f)
        keys = [name + "_" + str(s) for name in ARMS for s in (40, 85)]
        rows = []
        for idx, r in enumerate(data):
            i, j, w = r["group"], r["j"], r["word"]
            q = np.load(src / f"{i}-{j}.npy")
            with np.load(folder / "eval" / f"{i}.npz") as f:
                if f["words"][j] != w:
                    raise ValueError("Invalid reference")
                target = strokes(f[f"t{j}"])
            paths = {}
            delta = {}
            for arm in keys:
                if r["changed"][arm]:
                    paths[arm] = strokes(materialize(q, params, r, idx, arm))
                a, b = r["scores"][arm], r["scores"]["g20"]
                delta[arm] = float(np.sqrt(a[1] * a[2] / (b[1] * b[2])) - 1)
            pr = personal[idx]
            if (i, j, w) != (pr["group"], pr["j"], pr["word"]):
                raise ValueError("Mismatched calibration row")
            if pr["changed"]["personal"]:
                paths["personal"] = strokes(
                    np.load(root / ("personal-" + mode) / f"{i}-{j}.npy")
                )
            a, b = pr["scores"]["personal"], pr["scores"]["g20"]
            delta["personal"] = float(np.sqrt(a[1] * a[2] / (b[1] * b[2])) - 1)
            rows.append(
                dict(
                    id=i,
                    j=j,
                    w=w,
                    ref=target,
                    base=strokes(q),
                    paths=paths,
                    delta=delta,
                    flag=r["flag"] or bool(suspected(mode, r)),
                    review=suspected(mode, r),
                    unseen=r["unseen"],
                )
            )
        report["panels"][mode] = dict(
            rows=rows,
            writers=summary["writers"],
            stats={k: summary["arms"][k] for k in keys} | {"personal": personal_stats},
        )
    template = Path(__file__).with_name("stylus_warp.html").read_text()
    raw = json.dumps(
        report, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    (root / "report.html").write_text(template.replace("__REPORT__", raw))


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
