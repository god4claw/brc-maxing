"""NC BRUSH pilot. Only original, character-aligned recordings; no resamplings."""

import json
from pathlib import Path
import re
import sys
import time
from zipfile import ZipFile
from unittest.mock import patch

import numpy as np
import torch

from training.stylus_brush import decode
from training.stylus_scale import memoize
from training.stylus_volume import full_prompt, ink, key, prefixes
from make_ref import to_ref


def words(record):
    if record is None:
        return
    s, p, c = record
    for m in re.finditer(r"(?<![a-zA-Z])[a-zA-Z]{2,16}(?![a-zA-Z])", s):
        w = m.group()
        ix = np.flatnonzero((c >= m.start()) & (c < m.end()))
        if len(ix) < 10 or len(np.unique(c[ix])) != len(w) or np.ptp(p[ix, 1]) < 1:
            continue
        breaks = (np.diff(ix) > 1) | (p[ix[:-1], 2] > 0.5)
        strokes = np.split(p[ix, :2], np.flatnonzero(breaks) + 1)
        q = to_ref(strokes)
        if 80 <= len(q) <= 760:
            yield w, q


def separate(records):
    tests = {}
    held = set()
    for path in sorted(records, key=key):
        for w, q in records[path]:
            if len(tests) < 4 and w.islower() and 3 <= len(w) <= 10 and w not in tests:
                tests[w] = q
                held.add(path)
    used = set(tests)
    seen = {q.tobytes() for q in tests.values()}
    rows = []
    for path in sorted(records, key=key):
        if path in held:
            continue
        for w, q in records[path]:
            if w.lower() in used or q.tobytes() in seen:
                continue
            used.add(w.lower())
            seen.add(q.tobytes())
            rows.append((q, w, None))
    return rows, tests


def prepare(archive, root):
    torch.set_num_threads(2)
    model = ink.pen_model()
    folder = root / "local" / "b00p"
    folder.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as z:
        names = [k for k in z.namelist() if re.fullmatch("BRUSH/[0-9]+/[0-9]+", k)]
        i = 0
        for author in sorted({k.split("/")[1] for k in names}, key=key):
            paths = [k for k in names if k.split("/")[1] == author]
            rows, test = separate(
                {path: list(words(decode(z.read(path)))) for path in paths}
            )
            if len(test) != 4 or len(rows) < 256:
                print("skip", len(rows), file=sys.stderr, flush=True)
                continue
            np.savez_compressed(
                root / "local" / f"{i}.npz",
                words=[w for _, w, _ in rows],
                targets=list(test),
                **{f"t{j}": q for j, q in enumerate(test.values())},
                **{f"r{j}": q for j, (q, _, _) in enumerate(rows)},
            )
            (folder / f"{i}.txt").write_text(" ".join(test))
            times = {}
            with patch.object(model, "reference", memoize(model.reference)):
                for n in prefixes(len(rows)):
                    start = time.perf_counter()
                    state = full_prompt(rows[:n])
                    times[str(n)] = time.perf_counter() - start
                    torch.save(state, folder / f"{i}-{n}.pt")
            print(json.dumps(dict(group=i, unique=len(rows), times=times)), flush=True)
            i += 1
            if i == 8:
                break
        if not i:
            raise ValueError("No matching writers")
        (folder / "ready").touch()


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
