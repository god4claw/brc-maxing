"""Read a few distinct scan pages per writer from HWR200 without downloading whole ZIPs."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import struct
import zlib
import time
from pathlib import Path
import cv2
import numpy as np
import httpx


URL = "https://huggingface.co/datasets/AntiplagiatCompany/HWR200/resolve/main/"


def read_range(url, start, end):
    for attempt in range(3):
        try:
            with httpx.stream(
                "GET",
                url,
                headers={"Range": f"bytes={start}-{end}"},
                follow_redirects=True,
                timeout=45,
            ) as r:
                if r.status_code != 206 or not r.headers.get(
                    "content-range", ""
                ).startswith(f"bytes {start}-"):
                    raise ValueError(f"Unexpected range {r.status_code}")
                return r.read()
        except (ValueError, httpx.HTTPError):
            if attempt == 2:
                raise
            time.sleep(2)


def members(file):
    url = URL + file["path"]
    tail = read_range(url, file["size"] - 1300000, file["size"] - 1)
    group = {}
    for entry in tail.split(b"PK\x01\x02")[1:]:
        vals = struct.unpack("<6H3I5H2I", entry[:42])
        name = entry[42 : 42 + vals[9]].decode()
        if (
            "скан" not in name.lower()
            or not name.lower().endswith((".jpg", ".jpeg", ".png"))
            or vals[-1] >= 2**32 - 1
        ):
            continue
        writer = int(name.split("/")[1])
        group.setdefault(writer, []).append((name, vals[7], vals[-1], vals[3], vals[6]))
    return [(url, k, v) for k, v in group.items()]


def scan(url, entry):
    _, size, offset, method, crc = entry
    buf = read_range(url, offset, offset + size + 511)
    assert buf[:4] == b"PK\x03\x04"
    a = 30 + sum(struct.unpack("<HH", buf[26:30]))
    raw = buf[a : a + size]
    if method == 8:
        raw = zlib.decompress(raw, -15)
    assert zlib.crc32(raw) == crc
    g = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
    if g is None or g.shape[0] < g.shape[1]:
        return []
    g = cv2.resize(
        g, (int(2100 * g.shape[1] / g.shape[0]), 2100), interpolation=cv2.INTER_AREA
    )
    mask = cv2.adaptiveThreshold(
        g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 42
    )
    mask[g > min(166, np.percentile(g, 80) - 55)] = 0
    mask[:60] = mask[-60:] = 0
    mask[:, :80] = mask[:, -80:] = 0
    for shape in [(1, 125), (200, 1)]:
        mask -= cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
    from corpus import rows
    return list(rows(mask))


def process(job):
    url, i, entries = job
    out = args.out / f"w{i:03}.npz"
    if out.exists():
        return
    entries.sort(key=lambda t: (not t[0].lower().endswith("/2.jpg"), t[0]))
    parts = {}
    for n, e in enumerate(entries[: args.pages]):
        try:
            for j, part in enumerate(scan(url, e)):
                parts[f"p{n}_{j}"] = cv2.imencode(".png", 255 - 255 * part)[1]
        except Exception as exc:
            print(i, type(exc).__name__, str(exc)[:65], flush=True)
        if len(parts) >= 52 and n >= args.min_pages-1:
            break
    print(i, len(parts), flush=True)
    if parts:
        np.savez(out, **parts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--groups", type=int, default=3)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--pages", type=int, default=5)
    p.add_argument("--min-pages", type=int, default=2)
    args = p.parse_args()
    if not 1 <= args.min_pages <= args.pages:
        p.error("Expected 1 <= min-pages <= pages")
    cv2.setNumThreads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    files = httpx.get(
        "https://huggingface.co/api/datasets/AntiplagiatCompany/HWR200/tree/main",
        timeout=30,
    ).json()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(args.start, args.start + args.groups * 20, 20):
            file = next(f for f in files if f["path"] == f"hwr200_{i}_{i + 19}.zip")
            print(file["path"], flush=True)
            list(pool.map(process, members(file)))
