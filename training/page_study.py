"""Cross-page study. The generator never sees the query page."""

from pathlib import Path
import argparse
from collections import defaultdict
import hashlib
import json
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from app import ink, joins, pen, styles
from training import fit_lora
from training.condition_study import signature, clock

WORDS = ("формула", "точка", "множество", "причём", "значение", "следует")


def partition(data):
    pages = defaultdict(list)
    hashes = set()
    for key in sorted(data):
        q = data[key]
        digest = hashlib.sha256(q.tobytes()).digest()
        if digest in hashes:
            continue
        hashes.add(digest)
        pages[key.split("_")[0]].append((key, q))
    # Only inventory counts are used before splitting, no OCR or reference score.
    order = sorted(pages, key=lambda p: (-len(pages[p]), p))
    if len(order) < 5 or len(pages[order[4]]) < 4:
        return {}, []
    return {p: pages[p] for p in order[:4]}, pages[order[4]][:16]


def choose(pages, read):
    # Round-robin to avoid starving a page when capping the number of records.
    buckets = {p: [] for p in pages}
    seen = set()
    for i in range(max(map(len, pages.values()))):
        for p, items in pages.items():
            if i >= len(items) or len(buckets[p]) >= 64:
                continue
            key, q = items[i]
            w = read(q).strip()
            t = w.casefold()
            if (
                t in seen
                or len(w) > 32
                or sum(c.isalpha() for c in w) < 3
                or any(x in t for x in WORDS)
                or not 80 <= len(q) <= 1200
            ):
                continue
            seen.add(t)
            buckets[p].append((key, q, w))
    ordered = sorted(buckets.values(), key=len, reverse=True)
    total = [b[i] for i in range(len(ordered[0])) for b in ordered if i < len(b)][:64]
    n = min(16, len(ordered[0]), 4 * len(ordered[-1]))
    n -= n % 4
    if n < 4:
        return {}
    return {"one": ordered[0][:n], "balanced": total[:n], "prompt": total}


def run(args):
    torch.set_num_threads(2)
    model = ink.pen_model()

    def read(q):
        label = model.read(q).strip()
        return label if label == model.clean(label) else ""

    def features(q):
        return dict(emb=model._embed(q).tolist(), signature=signature(q).tolist())

    args.out.mkdir(exist_ok=True, parents=True)
    for f in sorted(args.folder.glob("w*.npz")):
        group = f.stem
        if not args.start <= int(group[1:]) < args.stop:
            continue
        with np.load(f, allow_pickle=False) as data:
            pages, hold = partition(data)
        subsets = choose(pages, read) if pages else {}
        if not subsets:
            print(
                json.dumps(dict(skip=group, counts=list(map(len, pages.values())))),
                flush=True,
            )
            continue

        def rows(k):
            return [(q, w, None) for _, q, w in subsets[k]]

        gallery = [features(q) for _, q in hold]
        print(
            json.dumps(
                dict(
                    reference=group,
                    bank=gallery,
                    real=[features(q) for _, q in pages[next(iter(pages))][:12]],
                    assignments={k: [a for a, _, _ in v] for k, v in subsets.items()},
                    gallery=[k for k, _ in hold],
                    words=sum(len(w.split()) for _, _, w in subsets["prompt"]),
                )
            ),
            flush=True,
        )
        for method in args.methods:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = clock()
            fit = rows(method if method in subsets else "prompt")
            branch = memory = None
            if method == "lora":
                state = fit_lora.train(fit, steps=args.steps)
            elif method == "context":
                from training.context_adapter import train

                state, branch = train(model, fit, args.steps)
            else:
                state = fit_lora.prompt(fit)
                if method == "memory":
                    from training.context_adapter import CharacterBank

                    memory = CharacterBank(model, fit)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "page.pt"
                torch.save(state, path)
                st = styles.load_adapter(path)
                extra = clock() - start
                size = path.stat().st_size
                if branch is not None:
                    size += sum(
                        t.numel() * t.element_size()
                        for t in branch.parameters()
                        if t.requires_grad
                    )
                if memory is not None:
                    size += memory.bytes
                for seed in args.seeds:
                    results = []
                    with torch.no_grad():
                        for j, word in enumerate(WORDS):
                            start = clock()
                            writer = pen.Writer(st, seed + j, 6)
                            if branch is not None:
                                writer.model.net.gout = branch
                            if memory is not None:
                                writer.code["keys"] = memory.keys(
                                    word, writer.code["keys"]
                                )
                            q, err, _ = writer.sample(word)
                            results.append(
                                dict(
                                    word=word,
                                    cer=float(err),
                                    seconds=clock() - start,
                                    **features(q),
                                )
                            )
                            if seed == args.seeds[0]:
                                np.savez_compressed(
                                    args.out / f"{group}-{method}-{j}.npz", pred=q
                                )
                    print(
                        json.dumps(
                            dict(
                                group=group,
                                method=method,
                                seed=seed,
                                extra=extra,
                                size=size,
                                mib=torch.cuda.max_memory_allocated() / 2**20
                                if torch.cuda.is_available()
                                else None,
                                values=results,
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--methods",
        nargs="+",
        choices=("prompt", "one", "balanced", "lora", "context", "memory"),
        default=["prompt", "one", "balanced"],
    )
    p.add_argument("--start", type=int, default=100)
    p.add_argument("--stop", type=int, default=120)
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--seeds", type=int, nargs="+", default=[177])
    with patch.object(joins, "network", return_value=None):
        run(p.parse_args())
