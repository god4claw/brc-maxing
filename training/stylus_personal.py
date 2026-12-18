"""Private per-user validation and refit for the English tablet research track."""

import argparse
import json
from pathlib import Path
import re
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

from app import ink, joins, pen, styles, legibility
from training.stylus_reading import classify
from training.stylus_minutes import fit
from training.stylus_minutes_study import select
from training.stylus_candidates import pool
from training.stylus_rank_study import grade
from training.stylus_rank import MotionProfile
from training.stylus_score import profile, expected
from training.stylus_shrink import shrink
from training.stylus_volume import full_prompt, key

OPTIONS = {
    "base": (0, 0),
    "early": (64, 100),
    "medium": (256, 100),
    "soft": (1536, 10),
    "partial": (1536, 35),
}


def split(rows):
    if not 24 <= len(rows) <= 1000:
        raise ValueError("Expected 24 to 1000 unique words")
    if len(set(w for w, q in rows)) != len(rows) or len(
        set(q.tobytes() for w, q in rows)
    ) != len(rows):
        raise ValueError("Use distinct words and trajectories")
    if not all(re.fullmatch("[a-z]{3,10}", w) for w, q in rows):
        raise ValueError("Expected 3 to 10 lowercase English letters")
    ordered = sorted(rows, key=lambda r: key("inner/" + r[0]))
    n = min(16, len(ordered) // 4)
    return ordered[n:], ordered[:n]


def encode(rows, root):
    refs = root / "refs"
    refs.mkdir(parents=True)
    state = full_prompt([(q, w, None) for w, q in rows])
    torch.save(state, refs / "0.pt")
    np.savez(
        refs / "0.npz",
        words=[w for w, q in rows],
        **{f"r{i}": q for i, (w, q) in enumerate(rows)},
    )
    return state


def build(root, base, name):
    n, f = OPTIONS[name]
    if not n:
        return base
    state = torch.load(root / f"0-{n}.pt", map_location="cpu", weights_only=True)
    return shrink(base, state, f)


def decision(results):
    """Use complete paired runs only. Keep the untrained model on ties."""
    scores = {}
    for name, rows in results.items():
        means = np.mean(rows, axis=0)
        scores[name] = dict(
            joint=float(np.sqrt(means[1] * means[2])),
            lifts=float(means[0]),
            exact=float(means[4]),
            cer=float(means[5]),
            retimed=float(means[6]),
            shape=float(means[7]),
            raw_cer=float(means[9]),
            raw_retimed=float(means[10]),
        )
    base = scores["base"]

    def eligible(m):
        return (
            all(m[k] <= base[k] + 1.0e-9 for k in ("cer", "retimed", "lifts", "shape"))
            and m["exact"] >= base["exact"]
            and m["joint"] <= 0.99 * base["joint"]
        )

    pick = min(
        (k for k, m in scores.items() if eligible(m)),
        key=lambda k: scores[k]["joint"],
        default="base",
    )
    return pick, scores


def check_selected(model, line, word, choice):
    """Preserve raw CER separately. Ignore only exact words with outer dollar signs."""

    def adjust(rate, sequence):
        if rate and classify(word, model.read(sequence)) == "edge":
            return 0.0
        return rate

    return (
        adjust(choice["cer"], line),
        adjust(choice["retime"], legibility.retime(line)),
    )


def personalize(src, dest, width_file, rank_file, budget=180):
    if not 1 <= budget <= 180:
        raise ValueError("Invalid budget")
    torch.set_num_threads(2)
    ink.pen_model()
    start = time.perf_counter()

    def left():
        return budget - (time.perf_counter() - start)

    with np.load(src, allow_pickle=False) as data:
        rows = [(w, data[f"r{i}"]) for i, w in enumerate(data["words"].tolist())]
    train, valid = split(rows)
    width = json.loads(width_file.read_text())["model"]
    rank = json.loads(rank_file.read_text())
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = dict(
        words=len(rows), withheld=len(valid), choice="base", rounds=0, budget=budget
    )

    def finish(state):
        tmp = dest / "adapter.tmp"
        torch.save(state, tmp)
        tmp.replace(dest / "adapter.pt")
        report["elapsed"] = time.perf_counter() - start
        (dest / "validation.json").write_text(
            json.dumps(report, allow_nan=False, indent=2)
        )
        print(json.dumps(report), flush=True)

    # Prepare a safe complete output before spending time on the optional search.
    baseline = full_prompt([(q, w, None) for w, q in rows])
    if left() < 5:
        return finish(baseline)
    with (
        tempfile.TemporaryDirectory() as folder,
        patch.object(joins, "network", return_value=None),
    ):
        root = Path(folder)
        base = encode(train, root)
        started = left()
        try:
            fit(root, [0], root, budget=max(0.01, 0.4 * started))
        except TimeoutError:
            return finish(baseline)
        reserve = (started - left()) * 1.35 + 3
        candidates = {}
        for name, (n, _) in OPTIONS.items():
            if n and not (root / f"0-{n}.pt").is_file():
                continue
            path = root / f"{name}.pt"
            torch.save(build(root, base, name), path)
            candidates[name] = styles.Style(path, "local-adapter")
        if len(candidates) == 1:
            return finish(baseline)
        with np.load(root / "refs/0.npz") as data:
            person, offset = profile(data, len(train), width)
        stats = MotionProfile.fit(train, rank)
        scores = {name: [] for name in candidates}
        for seed in range(3):
            block = {name: [] for name in candidates}
            for w, q in valid:
                for name, style in candidates.items():
                    if left() <= reserve:
                        break
                    writer = pen.Writer(
                        style, 19301 + int(key(w)[:6], 16) + 104729 * seed, 4
                    )
                    batch = pool(writer, w, expected(w, width) + offset, person[1])
                    opt = select(stats, rank, w, batch)
                    line = batch["lines"][opt["pick"]]
                    cer, retimed = check_selected(writer.model, line, w, opt)
                    block[name].append(
                        grade(line, q, w, cer, retimed) + [opt["cer"], opt["retime"]]
                    )
                if left() <= reserve:
                    break
            if any(len(v) != len(valid) for v in block.values()):
                break
            for name in candidates:
                scores[name].extend(block[name])
            report["rounds"] += 1
            print(
                json.dumps(dict(rounds=report["rounds"], remaining=left())), flush=True
            )
        if report["rounds"] < 2:
            return finish(baseline)
        pick, report["scores"] = decision(scores)
        if pick == "base" or left() <= 2:
            return finish(baseline)
        target = root / "refit"
        state = encode(rows, target)
        steps = OPTIONS[pick][0]
        if left() > 1:
            try:
                fit(target, [0], target, budget=left() - 0.5, steps=steps)
            except TimeoutError:
                return finish(baseline)
            if (target / f"0-{steps}.pt").exists():
                report["choice"] = pick
                return finish(build(target, state, pick))
        return finish(baseline)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "dest", "width", "rank"):
        p.add_argument(k, type=Path)
    p.add_argument("--budget", type=float, default=180)
    a = p.parse_args()
    personalize(a.src, a.dest, a.width, a.rank, a.budget)
