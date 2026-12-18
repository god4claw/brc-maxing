"""Paired adaptation audit. Inputs are public RHT extra paths or HWR200 trace_set archives."""

import argparse
import re
from collections import Counter
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from training.benchmark_writers import read_word
from training import fit_lora
from training.contour import distance
from app import ink, joins, pen, styles
from scrawler.common import DEVICE


def rows(root, group, model, test):
    if group.startswith("w_"):
        ref = root / group / "extra"
        data = [
            (read_word(ref, w), w, None)
            for w in "булок чаю французских ещё да этих мягких выпей".split()
        ]
        return data[:4], data[-2:] if test else data[4:6], []
    # Stress test the no-review path. OCR text is never a target or a reference label.
    with np.load(root / (group + ".npz"), allow_pickle=False) as d:
        pages = [
            page
            for page, n in Counter(
                k.split("_")[0] for k in sorted(d.files)
            ).most_common()
            if n >= 4
        ]
        if len(pages) < 2:
            return [], [], []
        data = []
        target = ["вектор", "решение"] if test else ["ответ", "задача"]
        for key in sorted(d.files):
            if key.split("_")[0] != pages[0]:
                continue
            q = d[key]
            word = model.read(q).strip()
            if (
                not re.fullmatch(r"[а-яёА-ЯЁ]{3,15}", word)
                or word.lower() in target
                or word.lower() in [w.lower() for _, w, _ in data]
            ):
                continue
            data.append((q, word, None))
            if len(data) == 4:
                break
        gallery = [d[key] for key in sorted(d.files) if key.split("_")[0] == pages[1]][
            :6
        ]
        return data, [(None, w, None) for w in target], gallery


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def sweep(data, tablet, grid):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    control = fit_lora.prompt(data, tablet=tablet)
    yield "prompt", control, now() - start, torch.cuda.max_memory_allocated() / 2**20
    for rank, steps in grid:
        torch.cuda.reset_peak_memory_stats()
        saved = {}
        start = now()

        def checkpoint(step, state, scores):
            elapsed = now() - start
            saved[step] = state, elapsed, torch.cuda.max_memory_allocated() / 2**20

        fit_lora.train(data, rank=rank, steps=steps, tablet=tablet, callback=checkpoint)
        for step, (state, seconds, peak) in saved.items():
            if step == steps or (rank == 4 and steps == 48 and step == 24):
                yield f"r{rank}s{step}", state, seconds, peak


@torch.no_grad()
def score(path, held, seed, example, attempts, gallery):
    model = ink.pen_model()
    style = styles.load_adapter(path)
    results = []
    for i, (q, word, _) in enumerate(held):
        torch.cuda.reset_peak_memory_stats()
        start = now()
        pred, err, _ = pen.Writer(style, seed + i, attempts).sample(word)
        elapsed = now() - start
        if example is not None:
            np.savez_compressed(
                f"{example}-{i}.npz", ref=q if q is not None else gallery[i], pred=pred
            )
        emb = model._embed(pred)
        result = dict(
            word=word,
            read=model.read(pred),
            cer=float(err),
            seconds=elapsed,
            emb=emb.tolist(),
            render_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        if q is not None:
            result.update(
                cosine=float(emb @ model._embed(q)), outline=distance(pred, q)
            )
        results.append(result)
    return results


def run(args):
    if torch.device(DEVICE).type != "cuda":
        raise RuntimeError("CUDA required for these measurements")
    if len(set(args.groups)) != len(args.groups):
        raise ValueError("Duplicate group")
    if args.samples:
        args.samples.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model = ink.pen_model()

    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                params=sum(p.numel() for p in model.net.parameters()),
            )
        ),
        flush=True,
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "candidate.pt"
        for group in args.groups:
            fit, held, gallery = rows(args.root, group, model, args.test)
            if len(fit) < 4:
                print(json.dumps(dict(skip=group, usable=len(fit))), flush=True)
                continue
            fit_lora.validate(fit, model)
            bank = gallery or [q for q, _, _ in held]
            print(
                json.dumps(
                    dict(
                        reference=group,
                        vectors=[model._embed(q).tolist() for q in bank],
                        real=[model._embed(q).tolist() for q, _, _ in fit],
                    )
                ),
                flush=True,
            )
            for name, state, seconds, peak in sweep(
                fit, group.startswith("w_"), [] if args.prompt_only else args.grid
            ):
                torch.save(state, path)
                for attempts in args.attempts:
                    for seed in args.seeds:
                        method = name if attempts == 2 else f"{name}x{attempts}"
                        example = (
                            args.samples / f"{group}-{method}-{seed}"
                            if args.samples
                            else None
                        )
                        result = score(path, held, seed, example, attempts, gallery)
                        print(
                            json.dumps(
                                dict(
                                    group=group,
                                    method=method,
                                    seed=seed,
                                    fit=seconds,
                                    peak_mib=peak,
                                    size=path.stat().st_size,
                                    test=args.test,
                                    values=result,
                                ),
                                ensure_ascii=False,
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("groups", nargs="+")
    p.add_argument("--test", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[451])
    p.add_argument("--attempts", type=int, nargs="+", default=[2])
    p.add_argument("--prompt-only", action="store_true")
    p.add_argument("--samples", type=Path)
    p.add_argument(
        "--grid",
        nargs="+",
        type=lambda s: tuple(map(int, s.split("/"))),
        default=[(4, 48), (2, 24), (8, 24)],
    )
    # JoinNet has seen HWR200. Exclude its proposals from both arms.
    from unittest.mock import patch

    with patch.object(joins, "network", return_value=None):
        run(p.parse_args())
