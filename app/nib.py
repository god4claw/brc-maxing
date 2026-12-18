"""Calibrate the pen from a real line and build closed ink paths for PDF and SVG."""

import cv2
import numpy as np


class References(list):
    """Preserve the visible stroke weight, lost when tracing a photo to its centreline."""

    def __init__(self, rows=(), weight=1.0):
        super().__init__(rows)
        self.weight = weight


def measure(gray):
    """Approximate stroke width / lowercase height. Skip scans without useful resolution."""
    if gray is None or gray.ndim != 2 or min(gray.shape) < 14:
        return None
    h, w = gray.shape
    if w < 3 * h:
        return None
    paper = np.percentile(gray, 75)
    dark = np.percentile(gray, 2)
    if paper - dark < 68:
        return None
    mask = (gray < (paper + dark) * 0.5).astype(np.uint8)
    for kernel in ((1, max(25, w // 6)), (max(15, int(0.88 * h)), 1)):
        mask -= cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
    if not 0.008 < mask.mean() < 0.32:
        return None
    heights = []
    for band in np.array_split(mask, max(1, w // (3 * h)), axis=1):
        y = np.nonzero(band)[0]
        if len(y) > 40:
            heights.append(np.ptp(np.percentile(y, [10, 90])))
    if not heights or np.median(heights) < 9:
        return None
    # The area of a long pen trace is length * width, its perimeter about 2 * length.
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    if perimeter < w:
        return None
    ratio = 2 * mask.sum() / perimeter / np.median(heights)
    return float(ratio) if 0.045 <= ratio <= 0.42 else None


def weight(values):
    useful = [v for v in values if v is not None and np.isfinite(v)]
    if not useful:
        return 1.0
    return round(
        float(np.clip(1 + 0.65 * (np.median(useful) / 0.165 - 1), 0.79, 1.22)), 3
    )


def outline(stroke, scale=1.0):
    """An offset curve with a rounded tip, gentle pressure changes and a consistent winding."""
    a = np.asarray(stroke, dtype=float)
    a = a[np.r_[True, np.linalg.norm(np.diff(a, axis=0), axis=1) > 0.035]]
    if len(a) == 1 or np.linalg.norm(np.ptp(a, axis=0)) < 0.42:
        angle = np.arange(12) * np.pi / 6
        return a.mean(0) + np.stack([np.cos(angle), np.sin(angle)], 1) * (0.87 * scale)
    if len(a) > 3:
        a[1:-1] = 0.18 * a[:-2] + 0.64 * a[1:-1] + 0.18 * a[2:]
    # A turnaround may collapse points into one another. Keep a finite normal there.
    a = a[np.r_[True, np.linalg.norm(np.diff(a, axis=0), axis=1) > 0.01]]
    if len(a) < 2:
        return outline(a, scale)
    delta = np.diff(a, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    unit = delta / lengths[:, None]
    tangent = np.vstack((unit[0], unit[:-1] + unit[1:], unit[-1]))
    mag = np.linalg.norm(tangent, axis=1)
    cusp = mag < 0.18
    tangent[cusp] = np.vstack([unit, unit[-1]])[cusp]
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = tangent[:, ::-1] * [1, -1]
    d = np.r_[0, np.cumsum(lengths)]
    taper = np.minimum(np.minimum(d, d[-1] - d) / 3.2, 1)
    width = 0.745 + 0.125 * tangent[:, 1] + 0.06 * np.abs(tangent[:, 0])
    width = np.convolve(np.pad(width, 1, mode="edge"), [0.2, 0.6, 0.2], mode="valid")
    width *= scale * (0.78 + 0.22 * taper)
    offset = normal * width[:, None]
    # The caps sweep around the endpoint instead of cutting the stroke flat.
    theta = (np.arange(1, 5) * np.pi / 5)[:, None]

    def tip(i):
        return width[i] * (np.cos(theta) * normal[i] + np.sin(theta) * tangent[i])

    return np.concatenate(
        [a + offset, a[-1] + tip(-1), (a - offset)[::-1], a[0] - tip(0)]
    )


def centerline(stroke, diameter):
    """Filter sub-nib fluctuations in arc length, preserving pen lifts and turns."""
    p = np.asarray(stroke, dtype=float)
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-5]]
    if len(p) < 3:
        return p
    v = np.diff(p, axis=0)
    lengths = np.linalg.norm(v, axis=1)
    unit = v / lengths[:, None]
    # Do not average across a cusp or a deliberate corner (e.g. a radical).
    corners = np.flatnonzero((unit[1:] * unit[:-1]).sum(1) < 0.45) + 1
    stops = np.r_[0, corners, len(p) - 1]
    result = p.copy()
    for lo, hi in zip(stops, stops[1:]):
        if hi - lo < 3:
            continue
        section = p[lo : hi + 1]
        s = np.r_[0, np.cumsum(lengths[lo:hi])]
        radius = np.minimum(np.minimum(s, s[-1] - s), 1.15 * diameter)
        delta = np.zeros_like(section)
        for offset, weight in ((0.5, 0.23), (1.0, 0.07)):
            for sign in (-1, 1):
                u = s + sign * offset * radius
                for axis in (0, 1):
                    delta[:, axis] += weight * (
                        np.interp(u, s, section[:, axis]) - section[:, axis]
                    )
        # Preserve small loops even in subscripts.
        norm = np.linalg.norm(delta, axis=1)
        result[lo : hi + 1] += (
            delta * np.minimum(1, 0.16 * diameter / np.maximum(norm, 1e-9))[:, None]
        )
    return result
