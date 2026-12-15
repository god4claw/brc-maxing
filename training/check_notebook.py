"""Paired geometry check on held-out words. Masks use black ink on white."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from app import script, styles


def compare(reference, paths):
    """Match the top left of each ink box, keeping the aspect ratio."""

    def bounds(points):
        points = points - points.min(0)
        w, h = points.max(0)
        if min(w, h) <= 0 or w > 150 * h:
            raise ValueError("Invalid word dimensions")
        return points / h, w / h

    ref, wr = bounds(reference.astype(float))
    pred, wp = bounds(np.concatenate(paths))
    width = int(np.ceil(max(wp, wr) * 80)) + 11

    def raster(points, predicted):
        out = np.zeros((91, width), np.uint8)
        pts = np.int32(np.rint(5 + 80 * points))
        if predicted:
            lines = np.split(pts, np.cumsum(list(map(len, paths)))[:-1])
            cv2.polylines(out, lines, False, 1, 2)
        else:
            out[pts[:, 1], pts[:, 0]] = 1
        return out

    def dist(a, b):
        return cv2.distanceTransform(1 - a, cv2.DIST_L2, 5)[b > 0].mean()

    a, b = raster(ref, False), raster(pred, True)
    return float((dist(a, b) + dist(b, a)) / 2), abs(np.log(wp / wr))


def evaluate(manifest, models):
    styles_to_score = [styles.Style(model, "georg") for model in models]
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    results = []
    previous = None
    for image, text, left, top, right, bottom in rows:
        if image != previous:
            page = cv2.imdecode(np.fromfile(manifest.parent / image, dtype=np.uint8), 0)
            previous = image
        if page is None or not (
            0 <= left < right <= page.shape[1] and 0 <= top < bottom <= page.shape[0]
        ):
            raise ValueError(f"Bad box for {image}")
        ref = np.argwhere(page[top:bottom, left:right] < 128)[:, ::-1]
        if len(ref) < 8:
            raise ValueError(f"Missing ink in {image}")
        pairs = []
        for style in styles_to_score:
            trials = []
            for seed in (923, 451, 892):
                result = script.render(
                    style.script,
                    text,
                    style.spacing,
                    seed,
                    6,
                    style.variation,
                    flow=style.flow,
                )
                if result is None:
                    raise ValueError(f"Unsupported text in {image}")
                score, paths, _ = result
                trials.append([*compare(ref, paths), float(score >= 1)])
            pairs.append(np.mean(trials, axis=0))
        results.append(pairs)
    if not results:
        raise ValueError("Empty manifest")
    a, b = np.array(results).transpose(1, 0, 2)
    return {
        "words": len(results),
        "baseline": a.mean(0).tolist(),
        "candidate": b.mean(0).tolist(),
        "closer": int((b[:, 0] < a[:, 0]).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("models", nargs=2, type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest, args.models)))
