"""Tablet-only word trials. Read the iPad partition in place, never unpack IAM."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from app import ink, joins, pen, styles
from make_ref import to_ref
from training.fit_lora import prompt


def decode(points, ranges):
    ids = sorted({i for run in ranges for i in run})
    if not ids or ids[0] < 0 or ids[-1] >= len(points):
        return None
    strokes = []
    prev = -2
    for i in ids:
        p = points[i]
        if i != prev + 1 or int(p["ev"]) == 0 or int(points[prev]["ev"]) == 2:
            strokes.append([])
        strokes[-1].append((float(p["x"]), float(p["y"])))
        prev = i
    xy = np.concatenate(strokes)
    if not np.isfinite(xy).all() or np.ptp(xy[:, 1]) <= 0:
        return None
    return to_ref(strokes)


def extract(z, name):
    out = {}
    for line in json.loads(z.read(name)).values():
        if str(line.get("is_word_segmentation_valid")).lower() != "true":
            continue
        for word in line["wholeword_segments"]:
            label = word.get("ocr_label", "")
            if not re.fullmatch(r"[a-z]{3,10}", label) or label in out:
                continue
            q = decode(line["word_stroke"], word["ranges"])
            if q is not None and 80 <= len(q) <= 760:
                out[label] = q
    return out


def split(pages, targets=5):
    """Fixed order, fifth document only for targets. One occurrence per word."""
    if len(pages) < 5:
        return [], []
    held = list(pages[4].items())[:targets]
    seen = {w for w, q in held}
    digests = {hashlib.sha256(q.tobytes()).digest() for w, q in held}
    fit = []
    for page in pages[:4]:
        count = 0
        for w, q in page.items():
            digest = hashlib.sha256(q.tobytes()).digest()
            if w in seen or digest in digests:
                continue
            seen.add(w)
            digests.add(digest)
            fit.append((q, w, None))
            count += 1
            if count == 16:
                break
        if not count:
            return [], []
    return fit, held


def ipad(archive, start, stop):
    with ZipFile(archive) as z:
        authors = defaultdict(list)
        for k in z.namelist():
            if k.startswith("Deepwriting Dataset/") and k.endswith(".json"):
                authors[k.split("/")[1]].append(k)
        for i, k in enumerate(sorted(authors)):
            if start <= i < stop:
                pages = [extract(z, x) for x in sorted(authors[k])[:5]]
                fit, held = split(pages)
                if len(fit) >= 8 and len(held) == 5:
                    yield i, fit, held
                else:
                    print(
                        json.dumps(dict(skip=i, counts=list(map(len, pages)))),
                        flush=True,
                    )


def russian(archive):
    from training.tablet_holdout import WORDS, split as exclude
    from training.tablet_parts import strokes

    with ZipFile(archive) as z:
        names = set(z.namelist())
        for i in (*range(10), 11, 12):
            rows = []
            for rec in range(1, 5):
                group = f"w_{i}_{rec}"
                for w in WORDS:
                    if z.namelist()[0] + group + "/extra/" + w in names:
                        rows.append(
                            (rec, w.replace("c", "с"), to_ref(strokes(z, group, w)))
                        )
            for r, w, q in rows:
                if r == 2:
                    yield i, exclude(rows, w), [(w, q)]


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    ink.pen_model()
    args.dest.mkdir(exist_ok=True, parents=True)
    records = (
        russian(args.archive) if args.ru else ipad(args.archive, args.start, args.stop)
    )
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "profile.pt"
        for i, fit, held in records:
            started = time.perf_counter()
            torch.save(prompt(fit, tablet=True), path)
            style = styles.load_adapter(path)
            for w, q in held:
                assert w not in [label for _, label, _ in fit]
                seed = 18293 + int(hashlib.sha256(w.encode()).hexdigest()[:6], 16)
                writer = pen.Writer(style, seed, 6)
                seq, err, _ = writer.sample(w)
                # Private local working files, discard after scoring.
                np.savez_compressed(
                    args.dest / f"{i}-{w}.npz",
                    base=seq,
                    truth=q,
                    words=[x[1] for x in fit],
                    **{f"r{j}": x[0] for j, x in enumerate(fit)},
                )
            print(
                json.dumps(
                    dict(
                        group=i,
                        fit=len(fit),
                        targets=len(held),
                        seconds=time.perf_counter() - started,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--ru", action="store_true")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=32)
    with patch.object(joins, "network", return_value=None):
        run(p.parse_args())
