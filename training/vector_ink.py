"""Small, strict centreline SVG interchange for pen trajectories, one sample per file."""

from pathlib import Path
import argparse
import re
from xml.etree import ElementTree

import numpy as np


def lines(q):
    q = np.asarray(q)
    if (
        q.ndim != 2
        or q.shape[1] != 3
        or not 1 <= len(q) <= 16000
        or not np.isfinite(q).all()
        or not np.isin(q[:, 2], [0, 1]).all()
        or q[-1, 2] != 1
    ):
        raise ValueError("Invalid deltas or pen lifts")
    return np.split(np.cumsum(q[:, :2], axis=0), np.flatnonzero(q[:-1, 2]) + 1)


def svg(q, height=96, width=2):
    """Fixed nib, retained pen order. A dot is an explicit zero-length segment."""
    if not (1 <= height <= 2048 and 0.1 <= width <= 32):
        raise ValueError("Invalid pen or height")
    strokes = lines(q)
    p = np.concatenate(strokes)
    if np.ptp(p[:, 1]) <= 0:
        raise ValueError("Zero height")
    ratio = height / np.ptp(p[:, 1])
    w = np.ptp(p[:, 0]) * ratio + 4 * width
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.4f} {height + 4 * width:.4f}" fill="none" stroke="#1a2431" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round">'
    ]
    for stroke in strokes:
        coords = (stroke - p.min(0)) * ratio + 2 * width
        pts = [f"{x:.4f},{y:.4f}" for x, y in coords]
        if len(pts) == 1:
            pts.append(pts[0])
        out.append('<path d="M' + " L".join(pts) + '"/>')
    return "\n".join(out + ["</svg>"])


_TOKEN = re.compile(r"[MLQCmlqc]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def read_svg(raw):
    """Data-only subset. Never evaluate CSS, external resources or scripts."""
    error = "Нужен SVG с осевыми линиями без заливки и трансформаций (M, L, Q, C или polyline)."
    if len(raw) > 1_500_000 or b"<!" in raw or b"\x00" in raw:
        raise ValueError(error)
    try:
        root = ElementTree.fromstring(raw.decode("utf-8-sig"))
    except (UnicodeError, ElementTree.ParseError) as exc:
        raise ValueError(error) from exc

    def name(node):
        return node.tag.removeprefix("{http://www.w3.org/2000/svg}")

    if name(root) != "svg":
        raise ValueError(error)
    result = []
    count = 0
    stack = [(root, None)]
    while stack:
        node, fill = stack.pop()
        tag = name(node)
        fill = node.get("fill", fill)
        if any(
            k
            not in {
                "fill",
                "stroke",
                "stroke-linecap",
                "stroke-linejoin",
                "stroke-width",
                "id",
                "viewBox",
                "width",
                "height",
                "d",
                "points",
                "version",
            }
            for k in node.attrib
        ):
            raise ValueError(error)
        if tag == "g" or node is root:
            stack.extend((child, fill) for child in reversed(node))
            continue
        if tag not in ("path", "polyline") or fill != "none" or len(node):
            raise ValueError(error)
        d = node.get("d", "") if tag == "path" else "M" + node.get("points", "")
        if _TOKEN.sub("", d).strip(" ,\n\r\t"):
            raise ValueError(error)
        tokens = _TOKEN.findall(d)
        if not tokens or tokens[0] not in ("m", "M"):
            raise ValueError(error)
        pos = np.zeros(2)
        i = 0
        while i < len(tokens):
            if tokens[i].isalpha():
                cmd = tokens[i]
                i += 1
            shape = cmd.upper()
            n = {"M": 1, "L": 1, "Q": 2, "C": 3}[shape]
            if i + 2 * n > len(tokens):
                raise ValueError(error)
            control = np.array(tokens[i : i + 2 * n], float).reshape(-1, 2)
            i += 2 * n
            if cmd.islower():
                control += pos
            if not np.isfinite(control).all() or np.max(np.abs(control)) > 1e6:
                raise ValueError(error)
            if shape == "M":
                result.append([])
                cmd = "l" if cmd == "m" else "L"
            if n == 1:
                points = control
            else:
                # De Casteljau subdivision, keeping exact endpoints.
                t = np.linspace(0, 1, 25)[1:, None, None]
                points = np.vstack([pos, control])[None]
                for _ in range(n):
                    points = points[:, :-1] * (1 - t) + points[:, 1:] * t
                points = points[:, 0]
            count += len(points)
            if count > 16000 or len(result) > 160:
                raise ValueError("Слишком длинная строка SVG.")
            result[-1].extend(points)
            pos = control[-1]
    if not result:
        raise ValueError(error)
    p = np.concatenate(result)
    span = np.ptp(p, axis=0)
    if span[1] <= 0 or span[0] > 60 * span[1]:
        raise ValueError(error)
    return [((np.asarray(s) - p.min(0)) * 2000 / span.max()).tolist() for s in result]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sample", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("--key", default="pred")
    args = p.parse_args()
    with np.load(args.sample, allow_pickle=False) as data:
        content = svg(data[args.key])
    with args.target.open("x", encoding="utf-8") as out:
        out.write(content)
