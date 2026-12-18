"""Fit a small per-writer residual on a frozen Russian pen denoiser."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from app import adapters, ink, nib
from training.fit_style import encode, example, records
from scrawler.common import DEVICE
from scrawler.text_model import ALPHA_BAR, MAX_POINTS


class ProfileCost:
    """Wall time including queued device work, plus process high-water RSS."""

    def __init__(self):
        self.data = {"device": str(DEVICE)}
        self.start = time.perf_counter()

    def finish(self, stage):
        device = torch.device(DEVICE)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
        stop = time.perf_counter()
        self.data[stage + "_seconds"] = round(stop - self.start, 3)
        if sys.platform in ("darwin", "linux"):
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            scale = 1024**2 if sys.platform == "darwin" else 1024
            self.data["process_peak_mib"] = round(peak / scale, 1)
        self.start = stop


def validate(rows, model, minimum=3):
    if not minimum <= len(rows) <= 64:
        raise ValueError(f"Нужно от {minimum} до 64 подписанных строк.")
    for i, (q, word, _) in enumerate(rows, 1):
        if (
            not isinstance(word, str)
            or not word.strip()
            or model.clean(word) != word
            or q.ndim != 2
            or q.shape[1] != 3
            or not max(80, len(word) + 1) <= len(q) <= MAX_POINTS
            or not np.isfinite(q).all()
            or not np.isin(q[:, 2], [0, 1]).all()
            or np.ptp(q[:, 1].cumsum()) < 0.01
        ):
            raise ValueError(f"Проверьте текст и штрихи в строке {i}.")


def frozen_backbone(net):
    """Private module state, shared read-only weight storage on CPU and Metal."""
    # Keep hooks, buffers, train/eval flags and the replacement head private.
    # Only the new low-rank matrices may be written by the optimizer. CUDA
    # RNNs can repack parameters in place, so retain a full copy there.
    shared = {
        id(p): torch.nn.Parameter(p.detach(), requires_grad=False)
        for p in net.parameters()
        if p.device.type in ("cpu", "mps")
    }
    return deepcopy(net, shared).eval().requires_grad_(False)


def _condition(rows, model, tablet):
    refs = [(q, w) for q, w, _ in rows]
    packed = encode(model, refs)
    packed["weight"] = torch.tensor(nib.weight(v for _, _, v in rows))
    packed["delta"] = torch.zeros_like(packed["semb"])
    if tablet:
        packed["delta"] = (model.net.src_emb[0:1] - model.net.src_emb[1:2]).detach()
    return packed


@torch.no_grad()
def prompt(rows, *, tablet=False, seed=614):
    """Build the frozen control without a backbone copy, optimizer or gradient steps."""
    model = ink.pen_model()
    validate(rows, model)
    torch.manual_seed(seed)
    packed = _condition(rows, model, tablet)
    # Keep the loader's version and backbone checks, with an exactly zero residual.
    branch = adapters.PenProjection(model.net.gout, 2).export()
    branch["down"].zero_()
    return {**{k: v.float().cpu() for k, v in packed.items()}, "pen_lora": branch}


def accentuate(model, base):
    """Strengthen author signals only. Preserve source, projection bias and sink."""
    direction = base["semb"] @ model.net.semb_proj.weight.detach().cpu().T
    return dict(base, delta=base["delta"] + 0.5 * direction, keys=base["keys"] * 1.5)


def preview_prompt(state, held, folder, *, tablet=False, preview=None, compare=False):
    from app.styles import load_adapter

    path = folder / "base.pt"
    torch.save(state, path)
    load_adapter(path)
    report = dict(dev=len(held), selected="prompt", domain="tablet" if tablet else "scan")
    if not held:
        if compare:
            raise ValueError("Для сравнения нужна отдельная фраза dev.")
        return path, report
    # Six samples are slow on CPU even for short phrases.
    attempts = 6 if torch.device(DEVICE).type == "cuda" else 2
    report["base"] = evaluate(path, held, 451, preview=preview, attempts=attempts)
    if compare:
        alternative = folder / "contrast.pt"
        torch.save(accentuate(ink.pen_model(), state), alternative)
        report["contrast"] = evaluate(
            alternative, held, 451, preview=preview, attempts=attempts
        )
        if prefer_trial(report["base"], report["contrast"], len(held)):
            path = alternative
            report["selected"] = "contrast"
    return path, report


def denoise_loss(net, style, keys, item, i):
    x, cond = item
    gen = torch.Generator().manual_seed(i)
    t = torch.randint(18, 94, (1,), generator=gen).to(DEVICE)
    noise = torch.randn(x.shape, generator=gen).to(DEVICE)
    a = ALPHA_BAR[t]
    z = a.sqrt() * x + (1 - a).sqrt() * noise
    xy, lift = net(z, t, cond, style, torch.zeros_like(x), keys)
    # MPS loss kernels can flatten only contiguous views.
    target = x[:, :, :2].contiguous()
    xy = xy.contiguous()
    move = F.smooth_l1_loss(xy, target)
    up = F.binary_cross_entropy_with_logits(
        lift.contiguous(), (x[:, :, 2].contiguous() + 1) / 2
    )
    # Compare velocities only within a continuous movement, never across pen lifts.
    pen_down = (x[:, :-1, 2] < 0).to(xy.dtype)
    velocity = F.smooth_l1_loss(
        xy.diff(dim=1), target.diff(dim=1), reduction="none"
    ).mean(-1)
    return (
        move
        + 0.06 * up
        + 0.15 * (velocity * pen_down).sum() / pen_down.sum().clamp(min=1)
    )

def train(rows, steps=32, rank=4, validation=(), seed=614, callback=None, tablet=False):
    if not 1 <= steps <= 1000 or rank not in (2, 4, 8):
        raise ValueError("Проверьте число шагов и ранг.")
    model = ink.pen_model()
    validate(rows, model)
    torch.manual_seed(seed)
    packed = _condition(rows, model, tablet)
    net = frozen_backbone(model.net)
    if torch.device(DEVICE).type == "cuda":
        # cuDNN needs training buffers to differentiate through a frozen GRU.
        net.gru.train()
        net.gru.dropout = 0.0
    style = net.semb_proj(packed["semb"]) + net.src_emb[1:2]
    if tablet:
        style = style + packed["delta"]
    keys = torch.cat([net.enc.sink[None], packed["keys"]], 1)
    net.gout = adapters.PenProjection(net.gout, rank)
    params = [net.gout.down, net.gout.up]
    optimizer = torch.optim.AdamW(params, lr=0.002, weight_decay=0.01)

    def prepare(data):
        return [example(model, q, w, packed["semb"]) for q, w, _ in data]

    fit, held = prepare(rows), prepare(validation)

    def snapshot():
        return {
            **{k: v.detach().float().cpu() for k, v in packed.items()},
            "pen_lora": net.gout.export(),
        }

    for step in range(steps + 1):
        if callback and step in {0, steps // 2, steps}:
            with torch.no_grad():
                scores = [
                    float(denoise_loss(net, style, keys, sample, 7864 + i)) for i, sample in enumerate(held)
                ]
            callback(step, snapshot(), scores)
        if step == steps:
            break
        optimizer.zero_grad(set_to_none=True)
        objective = denoise_loss(net, style, keys, fit[step % len(fit)], seed + step + 400)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 0.15, error_if_nonfinite=True)
        optimizer.step()
    result = snapshot()
    adapters.factors(result["pen_lora"])
    return result


def prepare(photos, folder):
    """Propose lines and transcripts for local review. Nothing enters training yet."""
    import cv2

    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    notes = []
    traces = {}
    for photo in photos:
        if len(notes) >= 64:
            break
        if photo.stat().st_size > 16_000_000:
            raise ValueError(f"Файл больше 16 МБ: {photo.name}")
        try:
            crops, _ = ink.scan(ink.photo(photo.read_bytes()), training_crops=True)
        except ValueError as exc:
            print(f"{photo.name}: {exc}")
            continue
        for crop in crops:
            if len(notes) >= 64:
                break
            try:
                q = ink.trace_crop(crop)
            except (ValueError, SystemExit):
                continue
            if len(q) > MAX_POINTS:
                continue
            i = len(notes)
            name = f"row-{i:02}.png"
            if not cv2.imwrite(str(folder / name), crop):
                raise OSError("Не удалось сохранить образец.")
            traces[str(i)] = q
            notes.append(
                dict(
                    image=name,
                    label=ink.pen_model().read(q),
                    split="review",
                    nib=nib.measure(crop),
                )
            )
    if not notes:
        raise ValueError("Не удалось выделить строки. Попробуйте отдельные фото строк.")
    np.savez_compressed(folder / "lines.npz", **traces)
    (folder / "lines.json").write_text(
        json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Строк на проверку: {len(notes)}. Сверьте label с PNG и замените review на fit у подходящих строк."
    )


def reviewed(folder, split="fit"):
    notes = json.loads((folder / "lines.json").read_text(encoding="utf-8"))
    # Use the saved image id, even if the reviewer deleted other entries or reordered the file.
    if any(str(note.get("image", "")).startswith("row-") for note in notes):
        rows = []
        used = set()
        with np.load(folder / "lines.npz", allow_pickle=False) as data:
            for note in notes:
                if note["split"] != split:
                    continue
                name = note["image"]
                key = int(name.removeprefix("row-").removesuffix(".png"))
                if name != f"row-{key:02}.png" or str(key) not in data or key in used:
                    raise ValueError("Проверьте имена и повторы строк в lines.json.")
                used.add(key)
                rows.append(
                    (data[str(key)].astype("float32"), note["label"], note.get("nib"))
                )
        return rows
    return records(folder, split)


def improves(base, candidate):
    """Treat the writer signal as a tie breaker after legibility."""
    return candidate["cer"] <= base["cer"] and candidate["cosine"] > base["cosine"]


@torch.no_grad()
def evaluate(path, held, seed, preview=None, *, reference_cache=None, on_line=None, attempts=2):
    from training.contour import distance
    from app import styles, pen

    style = styles.load_adapter(path)
    if reference_cache is None:
        reference_cache = {}
    values = []
    for i, (q, word, _) in enumerate(held):
        if on_line is not None:
            on_line()
        writer = pen.Writer(style, seed + i, attempts)
        pred, error, _ = writer.sample(word)
        if i not in reference_cache:
            reference_cache[i] = writer.model._embed(q)
        similarity = float(reference_cache[i] @ writer.model._embed(pred))
        values.append([error, similarity, distance(q, pred)])
        if preview is not None:
            preview.setdefault(path, []).append(pred)
    cer, cosine, contour = np.mean(values, axis=0)
    return dict(
        cer=float(cer),
        cosine=float(cosine),
        outline=float(contour),
        errors=[float(v[0]) for v in values],
    )


def prefer_trial(reference, trial, dev_size, *, exploratory=False):
    """One word was not predictive of transfer. Guard each individual reading too."""
    if not exploratory:
        # A small geometry gain must not outrank a correct transcription.
        if trial["cer"] == 0 and reference["cer"] > 0:
            return True
        if dev_size < 2 and trial["cer"] >= reference["cer"]:
            return False
        if any(
            b > a
            for a, b in zip(
                reference.get("errors", []), trial.get("errors", []), strict=True
            )
        ):
            return False
    return improves(reference, trial) and trial.get("outline", 0) <= reference.get(
        "outline", 0
    )


def select_profile(
    state,
    held,
    folder,
    seed=451,
    *,
    preview=None,
    compare_scan=False,
    exploratory=False,
    progress=None,
):
    from app.styles import load_adapter

    candidate = folder / "candidate.pt"
    torch.save(state, candidate)
    load_adapter(candidate)
    if not held:
        return candidate, dict(selected="unchecked")
    base = folder / "base.pt"
    bundle = state["pen_lora"]
    frozen = {**bundle, "up": torch.zeros_like(bundle["up"])}
    torch.save({**state, "pen_lora": frozen}, base)

    # All variants share the same frozen recogniser and ordered dev rows.
    # Do not keep embeddings across requests or persist them in the profile.
    references = {}
    total = len(held) * (3 if compare_scan else 2)
    current = 0

    def on_line():
        nonlocal current
        current += 1
        if progress is not None:
            progress(f"Сравниваю почерк · проверка {current} из {total}")

    def score(path):
        return evaluate(path, held, seed, preview=preview,
                        reference_cache=references, on_line=on_line)

    def better(reference, trial):
        return prefer_trial(reference, trial, len(held), exploratory=exploratory)

    control = score(base)
    report = dict(dev=len(held), base=control)
    if compare_scan:
        # Keep the legacy conditioning when native tablet conditioning loses.
        legacy = folder / "scan.pt"
        torch.save(
            {**state, "delta": torch.zeros_like(state["delta"]), "pen_lora": frozen},
            legacy,
        )
        report["scan"] = score(legacy)
        if not better(report["scan"], control):
            base, control = legacy, report["scan"]
    trial = score(candidate)
    ok = better(control, trial)
    path = candidate if ok else base
    return path, dict(
        **report,
        selected="lora" if ok else "prompt",
        domain="tablet" if compare_scan and path != legacy else "scan",
        lora=trial,
    )


def main():
    import tempfile
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    draft = sub.add_parser("prepare", help="Предложить строки для проверки")
    draft.add_argument("folder", type=Path)
    draft.add_argument("photos", nargs="+", type=Path)
    fit = sub.add_parser("train", help="Обучить на строках с пометкой fit")
    fit.add_argument("folder", type=Path)
    fit.add_argument("output", type=Path)
    modes = fit.add_mutually_exclusive_group()
    modes.add_argument("--compare-style", action="store_true", help="Сравнить два профиля без обучения на отложенных фразах")
    modes.add_argument("--prompt-only", action="store_true", help="Собрать профиль без дообучения")
    fit.add_argument("--steps", type=int, help="По умолчанию от 32 шагов, минимум один проход по fit")
    fit.add_argument("--rank", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.action == "prepare":
        prepare(args.photos, args.folder)
        return
    if args.output.exists():
        parser.error("Адаптер уже существует. Выберите новое имя.")
    cost = ProfileCost()
    rows = reviewed(args.folder)
    held = reviewed(args.folder, "dev")
    model = ink.pen_model()
    if held:
        if {s.casefold() for _, s, _ in rows} & {s.casefold() for _, s, _ in held}:
            parser.error("В dev оставьте текст, которого нет в fit.")
        validate(held, model, minimum=1)
    cost.finish("prepare")
    frozen = args.prompt_only or args.compare_style
    if args.compare_style and not held:
        parser.error("Для сравнения нужна отдельная фраза dev.")
    if args.steps is None:
        args.steps = max(32, len(rows))
    state = prompt(rows) if frozen else train(rows, steps=args.steps, rank=args.rank)
    cost.finish("fit")

    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        if frozen:
            path, report = preview_prompt(state, held, Path(tmp), compare=args.compare_style)
        else:
            path, report = select_profile(state, held, Path(tmp))
        os.link(path, args.output)
    cost.finish("selection")
    print(
        json.dumps(
            dict(
                **report,
                device=str(DEVICE),
                cost=cost.data,
                profile_bytes=args.output.stat().st_size,
                lines=len(rows),
                steps=0 if frozen else args.steps,
                rank=0 if frozen else args.rank,
                parameters=0 if frozen else sum(state["pen_lora"][k].numel() for k in ("down", "up")),
            )
        )
    )


if __name__ == "__main__":
    main()
