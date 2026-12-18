"""Experimental partial diffusion from independent stylus letters, not the held word."""

from argparse import ArgumentParser
import hashlib
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
from app import ink
from scrawler.text_model import ADVANCE, ALPHA_BAR, SCALE_X, SCALE_Y, _plan
from scrawler.site_model import _edit_rate
from training.fit_style import example
from training.fit_lora import prompt
from training.stylus_study import russian
from training.tablet_parts import strokes, to_ref
from training.contour import distance


def scaffold(units):
    """Align body baselines, retaining ascenders and descenders and actual lifts."""
    rows = []
    offset = 0.0
    counts = []
    for c, paths in units:
        xy = np.concatenate(paths)
        low, top = np.min(xy, 0), np.max(xy, 0)
        if top[1] <= low[1]:
            raise ValueError("Flat letter")
        desc = 0.52 if c in "друфцщ" else 0.0
        asc = 0.48 if c in "бвф" else 0.25 if c in "йё" else 0.0
        scale = (1 + desc + asc) / (top[1] - low[1])
        width = (top[0] - low[0]) * scale
        ratio = np.clip(width, 0.44, 1.56) / max(width, 1e-5)
        block = []
        for path in paths:
            p = (path - [low[0], top[1]]) * scale
            p[:, 0] = p[:, 0] * ratio + offset
            p[:, 1] += desc
            block.append(p)
        counts.append(len(block))
        rows.extend(block)
        offset += width * ratio + 0.075
    q = to_ref(rows)
    ends = np.where(q[:, 2] == 1)[0][np.cumsum(counts) - 1] + 1
    return q, np.diff(np.r_[0, ends]).tolist()


@torch.no_grad()
def guided(model, text, fit, units, seed, light=False):
    if "".join(c for c, _ in units) != text or any(
        w.casefold() == text.casefold() for _, w, _ in fit
    ):
        raise ValueError("Check isolated letters and reference split")
    state = prompt(fit, tablet=True)
    device = model.net.src_emb.device
    semb = state["semb"].to(device)
    style = model.net.semb_proj(semb) + model.net.src_emb[:1]
    bank = torch.cat([model.net.enc.sink[None], state["keys"].to(device)], 1)
    q, durations = scaffold(units)
    if len(q) > 1200:
        raise ValueError("Sequence too long")
    x, cond = example(model, q, text, semb)
    ids = [model.stoi[c] for c in text]
    # The character boundaries in the scaffold are known, unlike a natural word.
    for key, v in zip(
        ("char", "prev", "next", "phase", "progress", "duration"),
        _plan(ids, durations),
        strict=True,
    ):
        cond[key] = torch.as_tensor(v, device=device, dtype=cond[key].dtype)[None]
    levels = [12, 28, 47] if light else [30, 55, 75]
    batch = 2 * len(levels)
    cond = {k: v.expand(batch, -1) for k, v in cond.items()}
    if not light:
        cond = {
            k: torch.cat(
                [
                    v,
                    torch.full_like(v, model.null_token)
                    if k in ("char", "prev", "next")
                    else v,
                ]
            )
            for k, v in cond.items()
        }
    noise = torch.randn(
        (batch, len(q), 3), generator=torch.Generator().manual_seed(seed)
    ).to(device)
    steps = torch.tensor(
        np.rint(np.linspace(np.repeat(levels, 2), 0, 10)),
        device=device,
        dtype=torch.long,
    )

    def mix(t, clean, eps):
        a = ALPHA_BAR[t][:, None, None]
        return a.sqrt() * clean + (1 - a).sqrt() * eps

    z = mix(steps[0], x, noise)
    clean = torch.zeros_like(z)
    for i, t in enumerate(steps):
        if light:
            xy, up = model.net(
                z, t, cond, style.expand(batch, -1), clean, bank.expand(batch, -1, -1)
            )
        else:
            xy, up = model.net(
                z.repeat(2, 1, 1),
                t.repeat(2),
                cond,
                style.expand(batch * 2, -1),
                clean.repeat(2, 1, 1),
                bank.expand(batch * 2, -1, -1),
            )
            xy = torch.lerp(xy[batch:], xy[:batch], 1.7)
            up = torch.lerp(up[batch:], up[:batch], 1.7)
        clean = torch.cat((xy, torch.tanh(up[..., None] * 0.5)), dim=2)
        if i + 1 < len(steps):
            a = ALPHA_BAR[t][:, None, None]
            eps = (z - a.sqrt() * clean) / (1 - a).sqrt()
            z = mix(steps[i + 1], clean, eps)
    xy = clean[:, :, :2].cpu().numpy() * [SCALE_X, SCALE_Y]
    xy[:, :, 0] += ADVANCE * np.arange(len(q))
    samples = np.zeros((batch, len(q), 3), dtype=np.float32)
    samples[:, 1:, :2] = np.diff(xy, axis=1)
    samples[:, :, 2] = (up > 0).cpu().numpy()
    samples[:, -1, 2] = 1
    errors = [_edit_rate(ids, read) for read in model._read(samples)]

    def score(i):
        return errors[i], distance(q, samples[i])

    return dict(
        guide=q,
        **{
            f"t{t}": samples[min((i * 2, i * 2 + 1), key=score)]
            for i, t in enumerate(levels)
        },
        selected=samples[min(range(batch), key=score)],
    )


def run(archive, out, light=False):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as z:
        for i, fit, held in russian(archive):
            word, _ = held[0]
            units = [(c, strokes(z, f"w_{i}_1", c)) for c in word]
            seed = 18293 + int(hashlib.sha256(word.encode()).hexdigest()[:6], 16)
            d = guided(ink.pen_model(), word, fit, units, seed, light)
            it = sorted(
                [
                    "булок",
                    "выпей",
                    "да",
                    "ещё",
                    "мягких",
                    "съешь",
                    "французских",
                    "чаю",
                    "этих",
                ]
            ).index(word)
            np.savez_compressed(out / f"{i}-{it}.npz", word=word, **d)
            print(i, word, len(d["guide"]), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--light", action="store_true")
    args = p.parse_args()
    run(args.archive, args.out, args.light)
