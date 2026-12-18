"""Public cross-page study with frozen Scrawler and independent pen diagnostics."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch
import numpy as np
import torch

from app import ink, joins, pen, styles
from training import fit_lora
from training.benchmark_writers import read_word
from training.contour import distance
from scrawler.common import DEVICE


def signature(q):
    """Two lengths of direction pairs within strokes. Ignore jumps across lifts."""
    features = []
    coords = q[:, :2].cumsum(axis=0)
    stroke = np.r_[0, np.cumsum(q[:-1, 2])]
    for lag in (2, 6):
        vec = coords[lag:] - coords[:-lag]
        phase = np.arctan2(vec[:, 1], vec[:, 0]) * 12 / (2 * np.pi)
        a, b = phase[:-lag], phase[lag:]
        ok = (
            (stroke[2 * lag :] == stroke[: -2 * lag])
            & (np.linalg.norm(vec, axis=1)[:-lag] > 1e-5)
            & (np.linalg.norm(vec, axis=1)[lag:] > 1e-5)
        )
        h = np.zeros((12, 12))
        for u in (0, 1):
            for v in (0, 1):
                i, j = np.floor(a).astype(int) + u, np.floor(b).astype(int) + v
                np.add.at(
                    h,
                    (i[ok] % 12, j[ok] % 12),
                    ((1 - abs(a - i)) * (1 - abs(b - j)))[ok],
                )
        if h.sum() == 0:
            raise ValueError("No continuous movement")
        features.extend((h / h.sum()).ravel())
    return np.array(features) / 2


def data(root, group, model, audit, volume=False):
    if group.startswith("w_"):

        def row(folder, w):
            if volume:
                from training.tablet_parts import ZipFile, strokes, to_ref

                with ZipFile(root) as z:
                    return to_ref(strokes(z, folder, w)), w, None
            return read_word(root / folder / "extra", w), w, None

        fit = [row(group, w) for w in ("булок", "чаю", "французских", "ещё")]
        other = group[:-1] + "2" if audit else group
        words = ["этих", "мягких"] if audit else ["мягких", "выпей"]
        if volume:
            from training.tablet_parts import expand

            fit = expand(root, group, fit, words)
        return fit, [row(other, w)[0] for w in words], words
    words = ["граница", "предел"] if audit else ["вектор", "решение"]
    if volume:
        words = ["граница", "предел", "пример", "задача", "теорема", "значит"]
    with np.load(root / (group + ".npz"), allow_pickle=False) as d:
        pages = [
            p
            for p, n in Counter(k.split("_")[0] for k in sorted(d.files)).most_common()
            if n >= 4
        ]
        if len(pages) < 2:
            return [], [], words
        # The target page is never used for fit, quality filtering or OCR.
        fit = []
        for key in sorted(d.files):
            if key.split("_")[0] == pages[1] or (
                not volume and key.split("_")[0] != pages[0]
            ):
                continue
            q = d[key]
            label = model.read(q).strip()
            if (
                not 3 <= len(label) <= 26
                or model.clean(label) != label
                or len([c for c in label if c.isalpha()]) < 3
                or any(w in label.lower() for w in words)
                or label.casefold() in [w.casefold() for _, w, _ in fit]
                or (volume and not 80 <= len(q) <= fit_lora.MAX_POINTS)
            ):
                continue
            fit.append((q, label, None))
            if len(fit) == (64 if volume else 4):
                break
        gallery = [d[k] for k in sorted(d.files) if k.split("_")[0] == pages[1]][:6]
        return fit, gallery, words


def variant(method, model, base, fit):
    if method == "joint":
        return variant("keys1.5", model, variant("gain1.5", model, base, fit), fit)
    if method == "prompt":
        return base
    if method == "lora":
        return fit_lora.train(fit, steps=24, tablet=bool(base["delta"].any()))
    if method.startswith("gain"):
        scale = float(method[4:])
        v = base["semb"] @ model.net.semb_proj.weight.detach().cpu().T
        return dict(base, delta=base["delta"] + (scale - 1) * v)
    if method.startswith("keys"):
        return dict(base, keys=base["keys"] * float(method[4:]))
    if method.startswith("tune"):
        from training.style_tune import refine

        return refine(model, base, fit, int(method[4:]))
    raise ValueError(method)


def clock():
    if torch.device(DEVICE).type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def run(args):
    torch.set_num_threads(2)
    model = ink.pen_model()

    def features(q):
        return dict(emb=model._embed(q).tolist(), signature=signature(q).tolist())

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "style.pt"
        for group in args.groups:
            fit, gallery, words = data(args.root, group, model, args.audit, args.volume)
            if len(fit) < (12 if args.volume and not group.startswith("w_") else 4):
                print(json.dumps(dict(skip=group, usable=len(fit))), flush=True)
                continue
            subsets = {
                "prompt": fit[:4],
                "dozen": fit[:12],
                "all": fit,
                "words": [r for r in fit if r[2] is None],
            }
            if "guided" in args.methods:
                from training.tablet_parts import ZipFile, compose, guided

                subsets["guided"] = subsets["words"]
                with ZipFile(args.root) as archive:
                    guides = {w: compose(archive, group, w) for w in words}
            fit_lora.validate(fit, model)
            start = clock()
            base = fit_lora.prompt(subsets["prompt"], tablet=group.startswith("w_"))
            elapsed = clock() - start
            print(
                json.dumps(
                    dict(
                        reference=group,
                        counts={k: len(v) for k, v in subsets.items()},
                        setup=elapsed,
                        real=[features(q) for q, _, _ in fit[:4]],
                        bank=[features(q) for q in gallery],
                    )
                ),
                flush=True,
            )
            for name in args.methods:
                start = clock()
                if args.volume and name != "prompt":
                    state = fit_lora.prompt(
                        [(q, w, None) for q, w, _ in subsets[name]],
                        tablet=group.startswith("w_"),
                    )
                else:
                    state = variant(name, model, base, fit)
                elapsed = clock() - start
                torch.save(state, path)
                st = styles.load_adapter(path)
                for seed in args.seeds:
                    results = []
                    with torch.no_grad():
                        for j, word in enumerate(words):
                            start = clock()

                            def draw(offset):
                                writer = pen.Writer(st, seed + j + offset, 6)
                                if name == "guided":
                                    return guided(writer, word, guides[word])
                                return writer.sample(word)

                            q, error, _ = draw(0)
                            original = float(error)
                            if args.retry and error > 0:
                                other, err, _ = draw(1000003)
                                if err < error:
                                    q, error = other, err
                            record = dict(
                                original=original,
                                word=word,
                                cer=float(error),
                                seconds=clock() - start,
                                **features(q),
                            )
                            if group.startswith("w_"):
                                record["outline"] = distance(q, gallery[j])
                            if args.samples:
                                np.savez_compressed(
                                    args.samples / f"{group}-{name}-{seed}-{j}.npz",
                                    pred=q,
                                    ref=gallery[j],
                                )
                            results.append(record)
                    print(
                        json.dumps(
                            dict(
                                group=group,
                                method=name,
                                seed=seed,
                                extra=elapsed,
                                values=results,
                            ),
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("groups", nargs="+")
    p.add_argument(
        "--methods", nargs="+", default=["prompt", "gain1.5", "gain2", "keys1.5"]
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[817])
    p.add_argument("--volume", action="store_true")
    p.add_argument("--retry", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--samples", type=Path)
    args = p.parse_args()
    if args.volume and (
        not args.audit
        or not set(args.methods) <= {"prompt", "dozen", "words", "all", "guided"}
    ):
        p.error("Use --volume with --audit and methods prompt dozen words all")
    if args.samples:
        args.samples.mkdir(exist_ok=True, parents=True)
    with patch.object(joins, "network", return_value=None):
        run(args)
