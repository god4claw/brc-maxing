"""Private, local-only diagnostic display. No links to source archives or raw pen events."""

import base64
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from training.stylus_rank import choose, lifts


def plot(seq):
    # Rasterize all columns using the same fixed pen and preserve aspect ratio.
    xy = seq[:, :2].cumsum(0)
    x, y = np.ptp(xy, axis=0)
    scale = min(640 / max(x, 0.001), 176 / max(y, 0.001))
    p = (xy - xy.min(0)) * scale + np.array(
        [(672 - x * scale) / 2, (208 - y * scale) / 2]
    )
    im = Image.new("L", (672, 208), 255)
    ink = ImageDraw.Draw(im)
    for stroke in np.split(p, np.flatnonzero(seq[:-1, 2] > 0.5) + 1):
        if len(stroke) == 1:
            a, b = stroke[0]
            ink.ellipse((a - 3, b - 3, a + 3, b + 3), fill=26)
        else:
            ink.line(
                [tuple(point) for point in stroke], fill=26, width=5, joint="curve"
            )
    buf = io.BytesIO()
    im.resize((336, 104), Image.Resampling.LANCZOS).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def export(root):
    report = json.loads((root / "audit.json").read_text())
    state = json.loads((root / "rank.json").read_text())
    data = json.loads((root / "test.json").read_text())
    diagnostics = root / "recognition.json"
    readings = (
        {(r["i"], r["j"]): r for r in json.loads(diagnostics.read_text())}
        if diagnostics.exists()
        else {}
    )
    rows = []
    with (root / "words.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "writer",
                "word_index",
                "cohort",
                "profile_words",
                "lifts_ref",
                "lifts_old",
                "lifts_new",
                "changed",
                "old_cer",
                "new_cer",
                "old_turn",
                "new_turn",
                "old_contour",
                "new_contour",
            ]
        )
        for r in data:
            i, j = r["writer"], r["word"]
            if j < 4:
                continue
            item = r["info"]
            a = item["base"]
            b = choose(item, "personal", state["weight"], state["margin"])
            with (
                np.load(root / "eval" / f"{i}.npz") as original,
                np.load(root / "pool" / f"{i}-{j}.npz") as batch,
            ):
                w = str(original["words"][j])
                seqs = [original[f"t{j}"], batch["lines"][a], batch["lines"][b]]
            counts = [lifts(q) for q in seqs]
            fa, fb = r["scores"][a], r["scores"][b]
            writer.writerow(
                [
                    i,
                    j,
                    "fresh",
                    r["count"],
                    *counts,
                    a != b,
                    fa[5],
                    fb[5],
                    fa[2],
                    fb[2],
                    fa[1],
                    fb[1],
                ]
            )
            ocr = readings.get((i, j))
            if readings and (
                not ocr or ocr["word"] != w or bool(ocr["old"]) != (fb[5] == 0)
            ):
                raise ValueError("Stale recognition audit")
            rows.append(
                dict(
                    author=i,
                    ocr=ocr,
                    word=w,
                    counts=counts,
                    delta=fb[0] - fa[0],
                    change=a != b,
                    read=fb[5] == 0,
                    images=[plot(q) for q in seqs],
                )
            )
    payload = dict(audit=report, rows=rows)
    template = Path(__file__).with_name("stylus_rank.html").read_text()
    (root / "report.html").write_text(
        template.replace(
            "__PAYLOAD__", json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
        )
    )


if __name__ == "__main__":
    export(Path(sys.argv[1]))
