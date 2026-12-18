"""Measure raw iPad sampling and visible turns, with no interpolation over pen lifts."""

from collections import defaultdict
from pathlib import Path
import json
import sys
from zipfile import ZipFile
import numpy as np
from training.stylus_study import decode


def inspect(points, word):
    ids = sorted({i for run in word["ranges"] for i in run})
    z = [points[i] for i in ids]
    xy = np.array([(int(p["x"]), int(p["y"])) for p in z], float)
    time = np.asarray([float(p["ts"]) for p in z])
    ev = np.asarray([int(p["ev"]) for p in z])
    dt = np.diff(time)
    ok = (ev[:-1] != 2) & (ev[1:] != 0) & (np.diff(ids) == 1)
    d = np.diff(xy, axis=0)
    mag = np.linalg.norm(d, axis=1)
    within = ok & (dt > 0) & (dt < 100) & (mag > 0)
    good = within[:-1] & within[1:]
    if not good.any():
        return []
    v = d / np.maximum(mag, 1.0e-6)[:, None]
    angle = np.rad2deg(np.arccos((v[:-1] * v[1:]).sum(1).clip(-1, 1)))
    speed = (mag[:-1] + mag[1:]) / np.maximum(dt[:-1] + dt[1:], 1.0)
    # Normalize per word, making comparisons robust to capture resolution.
    return [
        [float(t), float(a), float(s)]
        for t, a, s in zip(
            dt[:-1][good],
            angle[good],
            speed[good] / np.median(speed[good]),
            strict=True,
        )
    ]


def audit(archive, prior):
    groups = defaultdict(list)
    events = []
    words = 0
    with ZipFile(archive) as z:
        for path in z.namelist():
            if path.startswith("Deepwriting Dataset/") and path.endswith(".json"):
                groups[path.split("/")[1]].append(path)
        for i, k in enumerate(sorted(groups)):
            with np.load(prior / "local" / f"{i}.npz") as f:
                refs = {w: f[f"r{j}"] for j, w in enumerate(f["words"].tolist())}
            for path in sorted(groups[k]):
                for line in json.loads(z.read(path)).values():
                    if str(line.get("is_word_segmentation_valid")).lower() != "true":
                        continue
                    for segment in line["wholeword_segments"]:
                        w = segment.get("ocr_label")
                        if w not in refs:
                            continue
                        if not np.array_equal(
                            decode(line["word_stroke"], segment["ranges"]), refs[w]
                        ):
                            continue
                        events.extend(inspect(line["word_stroke"], segment))
                        words += 1
                        del refs[w]
    dt, a, v = np.array(events).T
    return dict(
        words=words,
        triples=len(a),
        delta_ms=np.percentile(dt, [10, 50, 90]).tolist(),
        median_relative_speed={
            str(lo): float(np.median(v[(a >= lo) & (a < hi)]))
            for lo, hi in [(0, 10), (10, 30), (30, 70), (70, 181)]
        },
    )


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1], Path(sys.argv[2]))))
