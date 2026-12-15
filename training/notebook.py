"""Extract a local ink mask for fit_script / fit_glyphs annotation.

Keep the EXIF-corrected pixel coordinates. Do not remove straight lines by
length: long fraction bars and narrow upright strokes are legitimate ink.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def ink_mask(rgb, contrast=34):
    """Separate dark or blue pen from lighter ruling using local paper colour."""
    if not 1 <= contrast <= 95:
        raise ValueError("Contrast must be between 1 and 95 percent")
    h, w = rgb.shape[:2]
    # Close over strokes, then smooth the estimated paper to follow shadows.
    r = max(4, min(h, w) // 110)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1,) * 2)
    paper = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, kernel)
    paper = cv2.blur(paper, (2 * r + 1,) * 2)
    # Blue ink absorbs red and green. Taking the weaker of these two
    # responses suppresses the red margin and avoids single-channel noise.
    strength = np.full((h, w), 255, np.uint8)
    for channel in (0, 1):
        bg = paper[:, :, channel]
        loss = cv2.subtract(bg, rgb[:, :, channel])
        ratio = cv2.divide(loss, np.maximum(bg, 40), scale=255)
        np.minimum(strength, ratio, out=strength)
    return strength >= round(255 * contrast / 100)


def extract(source, target, contrast=34):
    with Image.open(source) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    mask = ink_mask(rgb, contrast)
    if not mask.any() or mask.mean() > 0.35:
        raise ValueError("Проверьте освещение, границы листа и порог --contrast.")
    # Save losslessly, without the original image metadata or overwriting files.
    with target.open("xb") as out:
        Image.fromarray(np.where(mask, np.uint8(0), np.uint8(255))).save(out, "PNG")
    return float(mask.mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--contrast", type=int, default=34)
    args = parser.parse_args()
    print(f"{extract(args.source, args.target, args.contrast):.2%} ink")
