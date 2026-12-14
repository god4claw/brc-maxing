"""Convert cleaned ink masks to resampled pen-lift sequences. Reject incomplete traces."""

import argparse
import random
from pathlib import Path
import cv2
import numpy as np
import torch
import scrawler_trace as tr
from make_ref import to_ref


def pack(group, model, device):
    h = model.cfg["IMH"]
    images = [tr.to_input(x, h, 10**6) for _, x in group]
    widths = np.array([(im.shape[1] + 7) // 8 for im in images])
    batch = np.zeros((len(images), 1, h, max(widths) * 8), np.float32)
    for i, im in enumerate(images):
        batch[i, 0, :, : im.shape[1]] = tr.norm_img(im)
    with torch.inference_mode():
        out = tr.trace(
            model,
            torch.from_numpy(batch).to(device),
            torch.from_numpy(widths).to(device),
            maxlen=760,
        )
    for (key, _), im, result in zip(group, images, out):
        points = result["absu"] * h
        if not (85 < len(points) < 759 and np.isfinite(points).all()):
            continue
        ranges = tr.strokes_of(result["pen"])
        strokes = [points[a : b + 1] for a, b in ranges]
        render = np.zeros_like(im)
        for stroke in strokes:
            cv2.polylines(render, [np.int32(stroke)], False, 1, 6)
        ink = im < 155
        recall = (render * ink).sum() / max(1, ink.sum())
        precision = (
            cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8)) * render
        ).sum() / max(1, render.sum())
        if recall < 0.57 or precision < 0.67 or np.ptp(points[:, 1]) < h * 0.32:
            continue
        seq = to_ref(strokes)
        if 110 <= len(seq) <= 950:
            yield key, seq


def main(args):
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = tr.Tracer(str(args.base / "trace/weights"), device=device).model
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = []
    for f in sorted(args.folder.glob("*.npz")):
        if f.stem.isdigit() and int(f.stem) not in args.docs:
            continue
        dest = args.out / f.name
        if dest.exists():
            continue
        with np.load(f) as d:
            names = [
                k
                for k in d.files
                if not (
                    f.stem.isdigit()
                    and k.startswith("p1_")
                    and int(k.split("_")[1]) < 2
                )
            ]
            random.Random(f.stem).shuffle(names)
            for k in names[: args.limit]:
                img = cv2.imdecode(d[k], 0)
                jobs.append(((dest, k), img))
    jobs.sort(key=lambda t: t[1].shape[1] / t[1].shape[0])
    result = {}
    print(device, len(jobs), "candidates", flush=True)
    for i in range(0, len(jobs), args.batch):
        group = jobs[i : i + args.batch]
        for (f, k), seq in pack(group, model, device):
            result.setdefault(f, {})[k] = seq
        print(i + len(group), sum(len(d) for d in result.values()), flush=True)
    for f, d in result.items():
        np.savez_compressed(f, **d)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=Path("base"))
    p.add_argument("--limit", type=int, default=90)
    p.add_argument("--batch", type=int, default=80)
    p.add_argument("--docs", nargs="*", type=int, default=[])
    main(p.parse_args())
