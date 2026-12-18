"""Private G21 learning curves with stage-by-stage samples and a paired audit."""

import csv
import json
from pathlib import Path
import sys
import numpy as np
from training.stylus_rank_report import plot
from training.stylus_minutes import STEPS
from training.stylus_shrink import MIX


def read(path):
    return json.loads(path.read_text())


def export(root, prior):
    checks = root / "ocr-stages.json"
    readings = (
        {
            (split, i, j, k): (w, decoded, kind)
            for split, k, i, j, w, decoded, kind, flag in read(checks)
        }
        if checks.exists()
        else {}
    )
    step = str(read(root / "chosen.json")["step"])
    ratio = str(read(root / "mix" / "chosen.json")["step"])
    data = {"step": step, "ratio": ratio, "mix": list(map(str, MIX))}
    data["solo"] = [
        json.loads(line) for line in (root / "solo.log").read_text().splitlines()
    ]
    with (root / "compare.csv").open("w", encoding="utf-8-sig", newline="") as csv_out:
        writer = csv.writer(csv_out)
        writer.writerow(
            [
                "split",
                "writer",
                "word_index",
                "profile_words",
                "method",
                "joint",
                "lifts",
                "contour",
                "turn",
                "width",
                "exact",
                "cer",
                "retime",
                "shape",
                "position",
            ]
        )
        for name in ["dev", "test"]:
            report = read(root / f"{name}-summary.json")
            samples = []
            checkpoints = list(map(str, STEPS)) if name == "dev" else [step]
            groups = {"mix": data["mix"] if name == "dev" else [ratio]}
            if name == "test":
                groups["repeat"] = ["0"]
            source = {
                stage: root / d for d, stages in groups.items() for stage in stages
            }
            batches = [read(root / f"{name}-rows.json")]
            for d in groups:
                extra = read(root / d / f"{name}-summary.json")
                report["arms"].update(extra["arms"])
                batches.append(read(root / d / f"{name}-rows.json"))
            for r, *extras in zip(*batches, strict=True):
                for e in extras:
                    if (
                        any(r[k] != e[k] for k in ("group", "j", "size"))
                        or e["metrics"]["g20"] != r["metrics"]["g20"]
                    ):
                        raise ValueError("Mismatched control rows")
                    for k in ("picks", "metrics", "replaced"):
                        r[k].update(e[k])
                i, j = r["group"], r["j"]
                with np.load(prior / "eval" / f"{i}.npz") as original:
                    images = dict(real=plot(original[f"t{j}"]))
                    word = str(original["words"][j])
                for k in ["g20", *checkpoints, *source]:
                    src = (
                        prior / "pool" / f"{i}-{j}.npz"
                        if k == "g20"
                        else source.get(k, root) / name / f"{i}-{j}-{k}.npz"
                    )
                    with np.load(src) as f:
                        images[k] = plot(f["lines"][r["picks"][k]])
                ocr = {}
                for k in images.keys() - {"real"}:
                    if readings:
                        label, decoded, kind = readings[name, i, j, k]
                        if label != word or (kind == "exact") != r["metrics"][k][4]:
                            raise ValueError("Inconsistent OCR audit")
                        ocr[k] = [decoded, kind]
                values = {}
                for k, v in r["metrics"].items():
                    joint = (v[1] * v[2]) ** 0.5
                    stage = k.removeprefix("guard")
                    tag = {"0": "repeat", **{a: "mix" + a for a in data["mix"]}}.get(
                        stage, stage
                    )
                    if k.startswith("guard"):
                        tag = "guard_" + tag
                    writer.writerow([name, i, j, r["size"], tag, joint, *v])
                    values[k] = [joint, v[4]]
                samples.append(
                    dict(
                        id=i,
                        ocr=ocr,
                        w=word,
                        n=r["size"],
                        pictures=images,
                        result=values,
                        used=r["replaced"],
                    )
                )
            data[name] = dict(report=report, examples=samples)
    template = Path(__file__).with_name("stylus_minutes.html").read_text()
    content = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    (root / "report.html").write_text(template.replace("__PAYLOAD__", content))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
