"""Transfer the short-scale curvature of a tablet guide along the diffusion path."""

from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from app import ink
from scrawler.site_model import _edit_rate
from training.stylus_calibration import metrics, summarize


def bends(q):
    """Chord angle quantiles in degrees, excluding pen lifts and near stationary points."""
    d = q[1:, :2].astype(float)
    length = np.linalg.norm(d, axis=1)
    ok = (q[:-1, 2] == 0) & (length > 1e-5)
    valid = ok[1:] & ok[:-1]
    if valid.sum() < 5:
        return None
    d /= np.maximum(length[:, None], 1e-5)
    angle = np.rad2deg(np.arccos(np.clip((d[1:] * d[:-1]).sum(1)[valid], -1, 1)))
    return np.percentile(angle, [50, 75, 90])


def restore(q, guide, refs, *, model=None, word=None):
    """Leave endpoints and all gaps fixed. No random offsets, even for short strokes."""
    if (
        q.shape != guide.shape
        or q.ndim != 2
        or q.shape[1] != 3
        or not (np.isfinite(q).all() and np.isfinite(guide).all())
    ):
        raise ValueError("Need aligned, finite pen deltas")
    stats = [v for r in refs if (v := bends(r)) is not None]
    if not stats or bends(q) is None:
        return q.copy()
    target = np.median(stats, axis=0)
    # Deform the real guide by a low-frequency field from the diffusion model.
    # Split at BOTH sets of lifts, so a change of stroke can never leak into a neighbour.
    gen = np.cumsum(q[:, :2], axis=0, dtype=float)
    raw = np.cumsum(guide[:, :2], axis=0, dtype=float)
    offsets = np.zeros_like(gen)
    edges = np.flatnonzero((q[:-1, 2] > 0) | (guide[:-1, 2] > 0)) + 1
    kernel = np.array([1, 4, 10, 16, 19, 16, 10, 4, 1], float)
    kernel /= kernel.sum()
    for block in np.split(np.arange(len(q)), edges):
        if len(block) < 5:
            continue
        diff = raw[block] - gen[block]
        # Reflect the field about each endpoint, keeping first/last coordinates invariant.
        ext = np.pad(diff, ((4, 4), (0, 0)), mode="reflect", reflect_type="odd")
        smooth = np.column_stack([np.convolve(v, kernel, "valid") for v in ext.T])
        detail = diff - smooth
        detail[[0, -1]] = 0
        # Avoid overshooting if the predicted pen does not follow the original curve.
        limit = np.linalg.norm(detail, axis=1, keepdims=True)
        offsets[block] = detail * np.minimum(1, 0.052 / np.maximum(limit, 1e-6))

    def score(a):
        return np.mean(np.abs(np.log((bends(a) + 2) / (target + 2))))

    candidates = [q.copy()]
    for strength in (0.25, 0.5, 0.75, 1.0, 1.15):
        candidate = q.copy()
        candidate[1:, :2] += strength * np.diff(offsets, axis=0)
        if bends(candidate) is not None:
            candidates.append(candidate)
    if model is not None:
        ids = [model.stoi[c] for c in word]
        cer = [_edit_rate(ids, read) for read in model._read(candidates)]
        candidates = [q for q, e in zip(candidates, cer, strict=True) if e == min(cer)]
    return min(candidates, key=score)


def main(args):
    import torch

    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    model = ink.pen_model()
    results = {}
    cases = {}
    for file in sorted(args.comparison.glob("*.npz")):
        group = int(file.stem.split("-")[0])
        with np.load(file) as data, np.load(args.light / file.name) as src:
            word = str(data["word"])
            with np.load(args.fit / f"{group}-{word}.npz") as fit:
                if word in fit["words"]:
                    raise ValueError("Held word in fit")
                refs = [fit[f"r{i}"] for i in range(len(fit["words"]))]
            variants = {k: data[k] for k in ("base", "light")}
            variants["detail"] = restore(
                data["light"],
                src["guide"],
                refs,
                model=None if args.free_detail else model,
                word=word,
            )
            variants["combined"] = (
                restore(
                    data["guard"],
                    src["guide"],
                    refs,
                    model=None if args.free_detail else model,
                    word=word,
                )
                if len(data["guard"]) == len(src["guide"])
                and (
                    np.array_equal(data["guard"], data["strong"])
                    or np.array_equal(data["guard"], data["light"])
                )
                else data["guard"]
            )
            ids = [model.stoi[c] for c in word]
            truth = data["truth"]
            errors = {}
            for k, v in variants.items():
                err = _edit_rate(ids, model._read([v])[0])
                errors[k] = err
                row = metrics(v, truth, word, err) + [
                    float(abs(bends(v)[1] - bends(truth)[1]))
                ]
                results.setdefault(group, {}).setdefault(k, []).append(row)
            cases[file.name] = dict(
                errors=errors,
                bends={
                    k: bends(v).tolist()
                    for k, v in dict(truth=truth, **variants).items()
                },
            )
            np.savez_compressed(
                args.out / file.name, truth=truth, word=word, **variants
            )
    summary = summarize(results, {})
    summary["metrics"].append("absolute_angle_p75_error_degrees")
    summary["free_detail"] = args.free_detail
    summary["cases"] = cases
    args.report.write_text(json.dumps(summary))


if __name__ == "__main__":
    p = ArgumentParser()
    for name in ("comparison", "light", "fit", "out", "report"):
        p.add_argument(name, type=Path)
    p.add_argument("--free-detail", action="store_true")
    main(p.parse_args())
