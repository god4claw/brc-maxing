"""Measure full Russian grid once. No reference sample participates in selection."""

import argparse
from collections import defaultdict
from pathlib import Path
import json

import numpy as np
import torch

from app import ink
from scrawler.site_model import _edit_rate
from training.stylus_calibration import metrics, summarize
from training.contour import outline


def shape(q):
    xy = outline(q)
    return xy / (xy.amax(0) - xy.amin(0)).clamp_min(1e-5)


def rank(q, refs, i):
    x = shape(q)
    ds = []
    for y in refs:
        d = torch.cdist(x, y)
        ds.append((d.amin(0).mean() + d.amin(1).mean()).item() / 2)
    return int(np.argmin(ds) == i)


def compare(base, light, deep, dest):
    torch.set_num_threads(1)
    model = ink.pen_model()
    dest.mkdir(exist_ok=True, parents=True)
    stats = defaultdict(lambda: defaultdict(list))
    authors = sorted(set(int(f.stem.split("-")[0]) for f in base.glob("*.npz")))
    if len(authors) != 12:
        raise ValueError("Missing writers")
    cases = {}
    for i in range(9):
        files = [f"{g}-{i}.npz" for g in authors]
        with np.load(base / files[0]) as data:
            word = str(data["word"])
        keys = [model.stoi[c] for c in word]
        refs = []
        for file in files:
            with np.load(base / file) as b:
                refs.append(shape(b["truth"]))
        for idx, (file, g) in enumerate(zip(files, authors, strict=True)):
            with (
                np.load(base / file) as b,
                np.load(light / file) as a,
                np.load(deep / file) as d,
            ):
                if not all(str(data["word"]) == word for data in (b, a, d)):
                    raise ValueError("Different words")
                seq = dict(
                    base=b["base"],
                    width=b["no_profile"],
                    light=a["selected"],
                    strong=d["selected"],
                )
                err = {k: _edit_rate(keys, model._read([q])[0]) for k, q in seq.items()}
                pick = min(["light", "strong", "width"], key=err.get)
                seq["guard"] = seq[pick]
                err["guard"] = err[pick]
                for k, q in seq.items():
                    stats[g][k].append(metrics(q, b["truth"], word, err[k]))
                cases[file] = dict(
                    pick=pick,
                    errors=err,
                    hit={k: rank(q, refs, idx) for k, q in seq.items()},
                )
                np.savez_compressed(dest / file, truth=b["truth"], word=word, **seq)
    result = summarize(stats, {})
    result["cases"] = cases
    for k in seq:
        h = sum(r["hit"][k] for r in cases.values())
        print(k, "shape retrieval", h)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "light", "deep", "dest", "report"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.report.write_text(json.dumps(compare(a.base, a.light, a.deep, a.dest)))
