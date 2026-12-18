"""Noncommercial external check of the letter-conditioned width estimator only.

Kotani, Tellex and Tompkin, Generating Handwriting via Decoupled Style Descriptors,
ECCV 2020. https://github.com/brownvc/decoupled-style-descriptors
Read numeric payloads from original records without executing pickle instructions.
"""

import json
from collections import defaultdict
from pathlib import Path
import pickletools
import re
import sys
from zipfile import ZipFile

import numpy as np
from training.stylus_score import expected
from training.stylus_volume import key


def decode(raw):
    strings = []
    values = []
    for op, a, _ in pickletools.genops(raw):
        if op.name == "SHORT_BINUNICODE":
            strings.append(a)
        if op.name == "BINBYTES":
            values.append(a)
    if len(values) != 2 or not strings or "f8" not in strings or "<" not in strings:
        return None
    text = strings[0]
    if not text or len(values[0]) % 24:
        return None
    p = np.frombuffer(values[0], "<f8").reshape(-1, 3)
    if len(values[1]) != len(p) * len(text) * 8:
        return None
    labels = np.frombuffer(values[1], "<f8").reshape(len(p), len(text))
    if (
        not np.all(np.isfinite(p))
        or not np.isin(p[:, 2], [0, 1]).all()
        or not np.isin(labels, [0, 1]).all()
        or not np.all(labels.sum(1) == 1)
    ):
        return None
    return text, p, labels.argmax(1)


def collect(archive):
    writers = defaultdict(list)
    counts = defaultdict(int)
    skipped = 0
    with ZipFile(archive) as z:
        for path in z.namelist():
            if not re.fullmatch(r"BRUSH/[0-9]+/[0-9]+", path):
                continue
            author = path.split("/")[1]
            record = decode(z.read(path))
            if record is None:
                skipped += 1
                continue
            s, p, c = record
            counts[author] += len(s.split())
            for m in re.finditer(r"(?<![a-zA-Z])[a-zA-Z]{2,16}(?![a-zA-Z])", s):
                w = m.group().lower()
                mask = (c >= m.start()) & (c < m.end())
                if mask.sum() < 10 or len(np.unique(c[mask])) != len(w):
                    continue
                width, height = np.ptp(p[mask, :2], axis=0)
                if width > 0 and height > 0:
                    writers[author].append((path, w, np.log(width / height / len(w))))
    return writers, counts, skipped


def evaluate(archive, root):
    state = json.loads((root / "width.json").read_text())["model"]
    writers, counts, skipped = collect(archive)
    results = []
    for a, r in sorted(writers.items()):
        targets = {}
        seen = set()
        train = []
        used = set()
        for path, w, y in sorted(r, key=lambda row: key(row[0])):
            if len(targets) < 12 and w not in targets:
                targets[w] = y
                seen.add(path)
        for path, w, y in sorted(r, key=lambda row: key(row[1])):
            if w not in targets and w not in used and path not in seen:
                used.add(w)
                train.append(y - expected(w, state))
        if len(targets) < 12 or len(train) < 4:
            continue
        errors = np.array([y - expected(w, state) for w, y in targets.items()])
        row = {"fit": len(train), "prior": float(np.mean(abs(errors)))}
        for n in (4, 8, 16, 32, 64, 128, 256, 512, 1000, len(train)):
            if n <= len(train):
                shift = np.median(train[:n]) * n / (n + 5)
                row[str(n)] = float(np.mean(abs(errors - shift)))
        row["full"] = row[str(len(train))]
        results.append(row)
    summary = {}
    for n in [4, 8, 16, 32, 64, 128, 256, 512, 1000]:
        pairs = [
            [row[str(n)], row["full"], row["prior"]]
            for row in results
            if row["fit"] >= n
        ]
        if pairs:
            summary[n] = [len(pairs), *np.mean(pairs, 0).tolist()]
    out = dict(
        authors=len(writers),
        original_max=max(counts.values()),
        skipped=skipped,
        max_fit=max(r["fit"] for r in results),
        curve=summary,
    )
    print(out)
    (root / "brush.json").write_text(json.dumps(out))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
