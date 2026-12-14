"""Build a de-duplicated set of isolated pen lines locally. Never send source documents."""

from pathlib import Path
import argparse
import json
import hashlib
import cv2
import numpy as np
import pypdfium2 as pdf
from pypdfium2 import raw as r


def pen_mask(page):
    # Tablet exports store ink as long filled paths and the paper and inserted photos separately.
    objs = list(page.get_objects(max_depth=1))
    paths = [o for o in objs if o.type == 2 and r.FPDFPath_CountSegments(o) > 1000]
    if not paths or sum(r.FPDFPath_CountSegments(o) for o in paths) < 3600:
        return
    for o in objs:
        if o not in paths:
            page.remove_obj(o)
            o.close()
    bmp = page.render(scale=2100 / page.get_height(), grayscale=True)
    mask = (bmp.to_numpy().reshape(bmp.height, bmp.width) < 140).astype("uint8")
    bmp.close()
    return mask


def rows(mask):
    h, w = mask.shape
    ink = mask.sum(1)
    active = (ink > max(w * 0.007, np.percentile(ink, 90) * 0.14)).astype("uint8")
    active = cv2.morphologyEx(
        active[:, None], cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)
    )
    bounds = np.where(np.diff(np.r_[0, active.ravel(), 0].astype(int)))[0].reshape(
        -1, 2
    )
    for a, b in bounds:
        if not 19 < b - a < 92:
            continue
        row = mask[max(a - 4, 0) : b + 5]
        cols = np.flatnonzero(row.any(0))
        if not len(cols):
            continue
        # Shorter phrases trace more reliably than an entire line with several formulas.
        chunks = np.split(
            cols, np.where(np.diff(cols) > max(12, (b - a) * 0.47))[0] + 1
        )
        left = chunks[0][0]
        for j, chunk in enumerate(chunks):
            right = chunk[-1] + 1
            if j + 1 < len(chunks) and chunks[j + 1][-1] - left < 16 * (b - a):
                continue
            part = row[:, left:right]
            if (
                5 < (right - left) / (b - a) < 21
                and 0.045 < part.mean() < 0.31
                and part.any(0).mean() > 0.51
            ):
                yield np.pad(part, 6)
            if j + 1 < len(chunks):
                left = chunks[j + 1][0]


def extract(root, out):
    out.mkdir(exist_ok=True, parents=True, mode=0o700)
    docs = []
    seen = set()
    for i, f in enumerate(sorted(root.glob("*.pdf"))):
        info = dict(id=i, name=f.name, ink=0, lines=0)
        data = {}
        with pdf.PdfDocument(f) as doc:
            info["pages"] = len(doc)
            if "iOS" in doc.get_metadata_dict()["Producer"]:
                for k in range(len(doc)):
                    page = doc[k]
                    mask = pen_mask(page)
                    page.close()
                    if mask is None:
                        continue
                    info["ink"] += 1
                    for j, part in enumerate(rows(mask)):
                        sig = hashlib.sha256(part.tobytes()).digest()
                        if sig in seen:
                            continue
                        seen.add(sig)
                        data[f"p{k + 1}_{j}"] = cv2.imencode(".png", 255 - 255 * part)[
                            1
                        ]
        info["lines"] = len(data)
        if data:
            np.savez(out / f"{i:03}.npz", **data)
        docs.append(info)
        print(i, info["pages"], info["ink"], info["lines"], f.name, flush=True)
        (out / "manifest.json").write_text(
            json.dumps(docs, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    extract(args.root, args.out)
