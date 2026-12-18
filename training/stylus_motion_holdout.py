"""Construct additional, disjoint words from the existing evaluation documents."""

from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile
import numpy as np
from training.stylus_study import extract
from training.stylus_score import profile, expected
from training.stylus_volume import key


def prepare(root, d, q, archive):
    n = root / "extra"

    (n / "inputs").mkdir(parents=True)
    (n / "eval").mkdir(exist_ok=True)
    history = json.loads((d / "summary.json").read_text())["writers"]
    width = json.loads((d / "width.json").read_text())["model"]
    groups = defaultdict(list)
    with ZipFile(archive) as z:
        for k in z.namelist():
            if k.startswith("Deepwriting Dataset/") and k.endswith(".json"):
                groups[k.split("/")[1]].append(k)
        total = 0
        used = 0
        if len(groups) != 94:
            raise ValueError("Expected the G19 archive")
        for i, k in enumerate(sorted(groups)):
            paths = sorted(groups[k])
            h = history[str(i)]["hold"]
            words = []
            shift = 0.0
            if i >= 32 and h is not None:
                page = extract(z, paths[h])
                with (
                    np.load(q / "eval" / f"{i}.npz") as prev,
                    np.load(d / "local" / f"{i}.npz") as f,
                ):
                    block = set(prev["words"]) | set(f["words"])
                    if len(paths) > 4:
                        block.update(list(extract(z, paths[4]))[:5])
                    bad = {
                        prev[f"t{j}"].tobytes() for j in range(len(prev["words"]))
                    } | {f[f"r{j}"].tobytes() for j in range(len(f["words"]))}
                    person, shift = profile(f, len(f["words"]), width)
                    for w in sorted(
                        set(page) - block, key=lambda w: key("extra22/" + w)
                    ):
                        if page[w].tobytes() not in bad:
                            words.append(w)
                            bad.add(page[w].tobytes())
                        if len(words) == 6:
                            break
            if words:
                np.savez(
                    n / "eval" / f"{i}.npz",
                    words=words,
                    **{f"t{j}": page[w] for j, w in enumerate(words)},
                )
                used += 1
                total += len(words)
            cfg = dict(
                words=words,
                widths=[expected(w, width) + shift for w in words],
                slant=float(person[1]) if words else 0,
            )
            (n / "inputs" / f"{i}.json").write_text(json.dumps(cfg))
            if words:
                shutil.copyfile(q / "inputs" / f"{i}.pt", n / "inputs" / f"{i}.pt")
    print(used, total)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
