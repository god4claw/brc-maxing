"""Nested tablet volume and tuning study. Profiles, labels and predictions stay private."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from app import adapters, ink, joins, pen, styles
from training import fit_lora
from training.stylus_study import extract

SIZES = (4, 8, 16, 32, 64, 96)
LONG_SIZES = (4, 8, 16, 32, 64, 128, 256, 512, 1000)


def prefixes(count, sizes=LONG_SIZES):
    """Nested real-word prefixes. Never pad with a replay or exceed the study cap."""
    if count < 4:
        return []
    return sorted({n for n in sizes if n <= count} | {min(1000, count)})


def key(s):
    return hashlib.sha256(("g19:" + s).encode()).hexdigest()


def partition(pages):
    # Never test a word used as a target in the previous five-document experiment.
    previous = set(list(pages[4])[:5]) if len(pages) > 4 else set()
    for hold in [i for i in reversed(range(len(pages))) if i != 4] + [None]:
        candidates = (
            pages[hold]
            if hold is not None
            else {k: q for p in pages for k, q in p.items()}
        )
        words = sorted(set(candidates) - previous, key=key)[:4]
        if len(words) < 4:
            continue
        tests = {w: candidates[w] for w in words}
        if len({q.tobytes() for q in tests.values()}) != len(tests):
            continue
        seen = set(tests)
        hashes = {q.tobytes() for q in tests.values()}
        buckets = []
        for i, p in enumerate(pages):
            if i == hold:
                continue
            block = []
            for w in sorted(p, key=key):
                if w in seen or p[w].tobytes() in hashes:
                    continue
                seen.add(w)
                hashes.add(p[w].tobytes())
                block.append((i, w, p[w]))
            if block:
                buckets.append(block)
        records = [
            b[j]
            for j in range(max(map(len, buckets), default=0))
            for b in buckets
            if len(b) > j
        ]
        if len(records) >= 4:
            return hold, records, tests
    raise ValueError("Not enough distinct words for four targets and four references")


def corpus(path, start, stop):
    authors = defaultdict(list)
    with ZipFile(path) as z:
        for k in z.namelist():
            if k.startswith("Deepwriting Dataset/") and k.endswith(".json"):
                authors[k.split("/")[1]].append(k)
        for i, k in enumerate(sorted(authors)):
            if start <= i < stop:
                paths = sorted(authors[k])
                pages = [extract(z, x) for x in paths]
                counts = [
                    sum(
                        len(x.get("wholeword_segments", []))
                        for x in json.loads(z.read(path)).values()
                    )
                    for path in paths
                ]
                yield i, counts, partition(pages)


@torch.no_grad()
def full_prompt(rows):
    if len(rows) <= 64:
        return fit_lora.prompt(rows, tablet=True)
    # Research-only extended context. Do not relax the app import limits.
    model = ink.pen_model()
    for i in range(0, len(rows), 64):
        fit_lora.validate(rows[i : i + 64], model, minimum=1)
    torch.manual_seed(614)
    packed = fit_lora._condition(rows, model, True)
    branch = adapters.PenProjection(model.net.gout, 2).export()
    branch["down"].zero_()
    return {**{k: v.float().cpu() for k, v in packed.items()}, "pen_lora": branch}


def prepare(archive, root, start, stop, lora=False):
    torch.set_num_threads(2)
    torch.manual_seed(614)
    ink.pen_model()
    root.mkdir(exist_ok=True, parents=True)
    for i, counts, (hold, records, tests) in corpus(archive, start, stop):
        rows = [(q, w, None) for _, w, q in records]
        if lora and len(rows) < 16:
            continue
        sizes = (
            [16]
            if lora
            else sorted(set([n for n in SIZES if n <= len(rows)] + [len(rows)]))
        )
        if not lora:
            np.savez_compressed(
                root / f"{i}.npz",
                words=[w for _, w, _ in rows],
                pages=[p for p, _, _ in records],
                targets=list(tests),
                **{f"t{j}": q for j, q in enumerate(tests.values())},
                **{f"r{j}": q for j, (q, _, _) in enumerate(rows)},
            )
        bundle = root / f"b{i // 8:02}{'l' if lora else 'p'}"
        bundle.mkdir(exist_ok=True)
        timing = {}
        for size in sizes:
            t = time.perf_counter()
            state = (
                fit_lora.train(rows[:size], steps=24, rank=4, tablet=True)
                if lora
                else full_prompt(rows[:size])
            )
            elapsed = time.perf_counter() - t
            arm = "lora" if lora else str(size)
            torch.save(state, bundle / f"{i}-{arm}.pt")
            timing[arm] = elapsed
        (bundle / f"{i}.txt").write_text(" ".join(tests))
        print(
            json.dumps(
                dict(
                    group=i,
                    docs=len(counts),
                    tokens=sum(counts),
                    usable=len(rows),
                    hold=hold,
                    fit_pages=len(set(p for p, _, _ in records)),
                    times=timing,
                )
            ),
            flush=True,
        )
        if i % 8 == 7 or i == stop - 1:
            (bundle / "ready").touch()
    for b in root.glob("b*" + ("l" if lora else "p")):
        (b / "ready").touch()


@torch.no_grad()
def draw(folder, dest):
    torch.set_num_threads(2)
    ink.pen_model()
    dest.mkdir(exist_ok=True, parents=True)
    for path in sorted(folder.glob("*.pt"), key=lambda f: key(f.name)):
        i, arm = path.stem.split("-")
        out = dest / (path.stem + ".npz")
        if out.exists():
            continue
        words = (folder / f"{i}.txt").read_text().split()
        st = styles.Style(path, "local-adapter")
        if st.count != (16 if arm == "lora" else int(arm)):
            raise ValueError("Incorrect reference count")
        results = {}
        costs = []
        for j, w in enumerate(words):
            t = time.perf_counter()
            seed = 19301 + int(key(w)[:6], 16)
            q, err, _ = pen.Writer(st, seed, 4).sample(w)
            costs.append(time.perf_counter() - t)
            results[f"q{j}"] = q
        np.savez_compressed(out, words=words, seconds=costs, **results)
        print(path.stem, round(sum(costs), 4), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "lora", "draw"])
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int, default=94)
    args = p.parse_args()
    if args.action == "draw":
        with patch.object(joins, "network", return_value=None):
            draw(args.src, args.dest)
    else:
        prepare(args.src, args.dest, args.start, args.stop, args.action == "lora")
