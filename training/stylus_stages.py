"""Re-read frozen G21 candidates in equal-length batches."""

import sys
import json
import numpy as np
import torch
from pathlib import Path
from app import ink
from training.stylus_reading import classify
from collections import defaultdict, Counter


def audit(p, q):
    torch.set_num_threads(4)
    m = ink.pen_model()
    batches = defaultdict(list)
    for split in ["test", "dev"]:
        for sub in ["", "mix", "repeat"] if split == "test" else ["", "mix"]:
            for r in json.loads((p / sub / f"{split}-rows.json").read_text()):
                i, j = r["group"], r["j"]
                with np.load(q / "eval" / f"{i}.npz") as f:
                    w = str(f["words"][j])
                for k in (["g20"] if not sub else []) + list(r["replaced"]):
                    with np.load(
                        q / "pool" / f"{i}-{j}.npz"
                        if k == "g20"
                        else p / sub / split / f"{i}-{j}-{k}.npz"
                    ) as f:
                        line = f["lines"][r["picks"][k]]
                    batches[len(line)].append(
                        (split, k, i, j, w, line, r["metrics"][k][4])
                    )
    out = []
    for n, records in batches.items():
        for jp in range(0, len(records), 32):
            b = records[jp : jp + 32]
            for (split, k, i, j, w, line, flag), ids in zip(
                b, m._read([row[-2] for row in b]), strict=True
            ):
                read = "".join(m.itos[t] for t in ids if len(m.itos[t]) == 1)
                out.append([split, k, i, j, w, read, classify(w, read), flag])
    (p / "ocr-stages.json").write_text(json.dumps(out))
    print(Counter((s, k, t) for s, k, i, j, w, v, t, f in out))
    print(sum((w == v) != f for s, k, i, j, w, v, t, f in out))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
