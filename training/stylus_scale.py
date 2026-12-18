"""Extended scale run. Keep genuine ink and cyclic replays explicitly separate."""

import argparse
import json
from pathlib import Path
import re
import time
from unittest.mock import patch
from zipfile import ZipFile
from collections import defaultdict

import numpy as np
import torch

from training.stylus_volume import full_prompt, ink, key
from training.stylus_study import decode

VOLUMES = (128, 256, 512, 1000)


def captures(z, paths, held, excluded, seen):
    extra = []
    for p, path in enumerate(paths):
        if p == held:
            continue
        for line in json.loads(z.read(path)).values():
            if str(line.get("is_word_segmentation_valid")).lower() != "true":
                continue
            for obj in line["wholeword_segments"]:
                w = obj.get("ocr_label", "")
                if w in excluded or not re.fullmatch("[a-z]{3,10}", w):
                    continue
                q = decode(line["word_stroke"], obj["ranges"])
                if q is None or not 80 <= len(q) <= 760 or q.tobytes() in seen:
                    continue
                seen.add(q.tobytes())
                extra.append((q, w, None))
    return sorted(extra, key=lambda row: key(row[0].tobytes().hex()))


def extend(rows, n):
    if not rows or n < 1:
        raise ValueError("Missing samples")
    return (rows * ((n + len(rows) - 1) // len(rows)))[:n]


def memoize(fn):
    memory = {}

    def ref(q, w):
        k = (q.tobytes(), w)
        if k not in memory:
            memory[k] = fn(q, w)
        return memory[k]

    return ref


def run(root, archive, cold):
    torch.set_num_threads(2)
    model = ink.pen_model()
    meta = json.loads((root.parent / "summary.json").read_text())["writers"]
    files = defaultdict(list)
    with ZipFile(archive) as z:
        for path in z.namelist():
            if path.startswith("Deepwriting Dataset/") and path.endswith(".json"):
                files[path.split("/")[1]].append(path)
        for i, k in enumerate(sorted(files)):
            if cold and i not in (0, 24, 48, 72, 93):
                continue
            folder = root / "local" / f"b{i // 8:02}p"
            with np.load(root.parent / "local" / f"{i}.npz") as data:
                excluded = set(data["targets"])
                samples = [
                    (data[f"r{j}"], w, None)
                    for j, w in enumerate(data["words"].tolist())
                ]
                seen = {q.tobytes() for q, _, _ in samples} | {
                    data[f"t{j}"].tobytes() for j in range(4)
                }
                hold = meta[str(i)]["hold"]
                samples += captures(z, sorted(files[k]), hold, excluded, seen)
                if not cold:
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / f"{i}.txt").write_text(" ".join(data["targets"]))
                    np.savez_compressed(
                        root / "local" / f"{i}.npz",
                        words=[w for _, w, _ in samples],
                        targets=data["targets"],
                        **{f"t{j}": data[f"t{j}"] for j in range(4)},
                        **{f"r{j}": q for j, (q, _, _) in enumerate(samples)},
                    )
                times = {}
                for n in VOLUMES:
                    rows = extend(samples, n)
                    t = time.perf_counter()
                    if cold:
                        state = full_prompt(rows)
                    else:
                        with patch.object(model, "reference", memoize(model.reference)):
                            state = full_prompt(rows)
                    times[str(n)] = time.perf_counter() - t
                    if not cold:
                        torch.save(state, folder / f"{i}-{n}.pt")
                print(
                    json.dumps(
                        dict(
                            group=i,
                            unique=meta[str(i)]["usable"],
                            captures=len(samples),
                            times=times,
                        )
                    ),
                    flush=True,
                )
                if not cold and (i % 8 == 7 or i == 93):
                    (folder / "ready").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("--cold", action="store_true")
    a = p.parse_args()
    run(a.root, a.archive, a.cold)
