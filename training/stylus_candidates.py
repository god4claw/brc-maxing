"""Frozen four-draw tablet study. Never send real target ink to the sampler."""

from collections import defaultdict
import json
from pathlib import Path
import shutil
import sys
import time
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

from app import ink, joins, legibility, pen, styles
from app.transfer import features
from training.stylus_study import extract
from training.stylus_calibration import apply, geometry
from training.stylus_volume import key
from scrawler.site_model import _edit_rate


def holdout(page, words, forbidden):
    out = {}
    avoid = set(forbidden)
    for w in sorted(set(page) - set(words), key=lambda w: key("new/" + w)):
        b = page[w].tobytes()
        if b not in avoid:
            out[w] = page[w]
            avoid.add(b)
        if len(out) == 8:
            break
    return out


def prepare(root, prior, archive):
    from training.stylus_score import profile, expected

    cfg = json.loads((prior / "width.json").read_text())
    assert cfg["weight"] == 1.0
    history = json.loads((prior / "summary.json").read_text())["writers"]
    files = defaultdict(list)
    for name in ["eval", "inputs"]:
        (root / name).mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as z:
        for path in z.namelist():
            if path.startswith("Deepwriting Dataset/") and path.endswith(".json"):
                files[path.split("/")[1]].append(path)
        assert len(files) == len(history) == 94
        for i, k in enumerate(sorted(files)):
            paths = sorted(files[k])
            h = history[str(i)]["hold"]
            n = history[str(i)]["usable"]
            with np.load(prior / "local" / f"{i}.npz") as data:
                assert n == len(data["words"])
                denied = set(data["words"]) | set(data["targets"])
                if len(paths) > 4:
                    denied.update(list(extract(z, paths[4]))[:5])
                used = [data[f"r{j}"].tobytes() for j in range(n)]
                used.extend(data[f"t{j}"].tobytes() for j in range(4))
                extra = (
                    holdout(extract(z, paths[h]), denied, used) if h is not None else {}
                )
                targets = list(data["targets"]) + list(extra)
                person, shift = profile(data, n, cfg["model"])
                widths = [float(expected(w, cfg["model"]) + shift) for w in targets]
                np.savez_compressed(
                    root / "eval" / f"{i}.npz",
                    words=targets,
                    **{f"t{j}": data[f"t{j}"] for j in range(4)},
                    **{f"t{4 + j}": q for j, q in enumerate(extra.values())},
                )
                config = dict(words=targets, widths=widths, slant=float(person[1]))
                (root / "inputs" / f"{i}.json").write_text(json.dumps(config))
                shutil.copyfile(
                    prior / "local" / f"b{i // 8:02}p" / f"{i}-{n}.pt",
                    root / "inputs" / f"{i}.pt",
                )
                print(i, n, len(extra), flush=True)


def corrected(q, width, slant, w):
    f = features(q)
    if f is None:
        return q
    return apply(q, width - geometry(q, w), 0.45 * (slant - f[0]))


@torch.no_grad()
def pool(writer, w, width, slant):
    start = time.perf_counter()
    first, _, out = writer.sample(w)
    raw = out["lines"]
    candidates = raw + [writer.profile.transfer(q, features(q)) for q in raw]
    baseline = next(i for i, q in enumerate(candidates) if np.array_equal(q, first))
    gen = time.perf_counter() - start
    ids = [writer.model.stoi[c] for c in w]

    def errors(qs):
        return np.array([_edit_rate(ids, read) for read in writer.model._read(qs)])

    before = errors(candidates)
    new = [corrected(q, width, slant, w) for q in candidates]
    after = errors(new)
    selected = np.where((after <= before)[:, None, None], new, candidates)
    err = np.minimum(before, after)
    retimed = errors([legibility.retime(q) for q in selected])
    return dict(
        lines=selected,
        base=baseline,
        cer=err,
        retime=retimed,
        cos=out["cos"],
        gen=gen,
        checks=time.perf_counter() - start - gen,
    )


def draw(root):
    torch.set_num_threads(2)
    ink.pen_model()
    dest = root / "pool"
    dest.mkdir(exist_ok=True)
    with patch.object(joins, "network", return_value=None):
        for i in range(94):
            cfg = json.loads((root / "inputs" / f"{i}.json").read_text())
            if not cfg["words"]:
                continue
            st = styles.Style(root / "inputs" / f"{i}.pt", "local-adapter")
            for j, w in enumerate(cfg["words"]):
                path = dest / f"{i}-{j}.npz"
                if path.exists():
                    continue
                seed = 19301 + int(key(w)[:6], 16)
                writer = pen.Writer(st, seed, 4)
                result = pool(writer, w, cfg["widths"][j], cfg["slant"])
                np.savez_compressed(path, **result)
            print(i, len(cfg["words"]), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "draw":
        draw(Path(sys.argv[2]))
