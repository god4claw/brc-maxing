"""Local handwriting analysis, inference, and A4 page composition."""

import io
import sys
import re
from functools import cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps
from . import nib

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".runtime/scrawler"
sys.path.extend([str(MODEL), str(MODEL / "trace")])
W, H = 1240, 1754


def photo(raw):
    try:
        if len(raw) > 16_000_000:
            raise ValueError
        im = Image.open(io.BytesIO(raw))
        if im.width * im.height > 32_000_000 or min(im.size) < 16:
            raise ValueError
        im = ImageOps.exif_transpose(im)
        im.thumbnail((2100, 2100))
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=94)
        return out.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("Нужно читаемое фото JPG или PNG до 16 МБ и 32 Мп.") from None


def scan(data, *, training_crops=False):
    """Estimate row spacing and indentation. Keep row boxes and candidate crops across the page."""
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = gray.shape
    if w < 140:
        raise ValueError("Слишком маленькое фото. Снимите строку покрупнее.")
    mask = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 32
    )
    mask[gray > np.median(gray) - 90] = 0
    vertical = (mask.mean(axis=0) > 0.55).astype(np.uint8)
    mask[:, cv2.dilate(vertical, np.ones((7, 1), np.uint8)).ravel() > 0] = 0
    for size in [(max(20, w // 8), 1), (1, max(20, h // 4))]:
        mask -= cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(size[::-1], np.uint8))
    mask[:, : w // 60] = mask[:, w - w // 60 :] = 0
    density = mask.mean(axis=1)
    if density.max() < 0.025 or mask.mean() > 0.32:
        raise ValueError("Не вижу строки. Нужен тёмный текст на светлой бумаге.")
    active = (density > max(0.012, np.percentile(density, 90) * 0.18)).astype(np.uint8)
    active = cv2.morphologyEx(
        active[:, None], cv2.MORPH_CLOSE, np.ones((max(w // 250, 3), 1), np.uint8)
    )
    edges = np.flatnonzero(np.diff(np.r_[0, active.ravel(), 0].astype(int)))
    rows = []
    for a, b in edges.reshape(-1, 2):
        cols = np.where(mask[a:b].sum(0) > max(0, (b - a) * 0.06))[0]
        if len(cols) < w * 0.09 or b - a < 6 or cols[-1] - cols[0] < (b - a) * 3:
            continue
        rows.append((int(a), int(b), int(cols[0]), int(cols[-1])))
    # Wide photographs may still contain several separate lines.
    wide = 4 * h <= w <= 65 * h
    full_rows = [r for r in rows if r[3] - r[2] > 0.26 * w and r[1] - r[0] >= 0.08 * h]
    if wide and len(full_rows) >= 2:
        rows = full_rows
    elif wide:
        return [gray], {"rows": 1}
    if not rows:
        raise ValueError(
            "Не удалось выделить строки. Проверьте освещение и поворот листа."
        )
    metrics = {"rows": len(rows)}
    scale = W / w
    if len(rows) >= 3:
        centers = [(a + b) / 2 for a, b, _, _ in rows]
        starts = np.array([r[2] for r in rows]) * scale
        margin = int(np.clip(np.percentile(starts, 25), 35, 280))
        pitch = int(np.clip(np.median(np.diff(centers)) * scale, 39, 122))
        metrics.update(
            margin=margin,
            pitch=pitch,
            height=int(
                np.clip(
                    np.median([(b - a) * scale for a, b, _, _ in rows]) * 0.54,
                    11,
                    pitch * 0.45,
                )
            ),
            top=int(np.clip(rows[0][0] * scale, 24, 235)),
            indent=int(np.clip(np.percentile(starts, 75) - margin, 0, 180)),
            centered=abs((rows[0][2] + rows[0][3]) / w - 1) < 0.14
            and (rows[0][3] - rows[0][2]) < w * 0.72,
            right=int(np.clip((w - max(r[3] for r in rows)) * scale, 30, 180)),
        )
        # Count continuous, light rules independently from the darker handwriting mask.
        light = (gray < np.median(gray) - 12).astype(np.uint8)

        def rules(k, axis):
            marks = cv2.morphologyEx(light, cv2.MORPH_OPEN, np.ones(k, np.uint8))
            return int(
                np.count_nonzero(
                    np.diff(np.r_[False, marks.mean(axis) > 0.42].astype(int)) == 1
                )
            )

        metrics["paper"] = (
            "grid"
            if rules((max(10, h // 8), 1), 0) >= 8
            else ("lined" if rules((1, max(10, w // 8)), 1) >= 8 else "plain")
        )
        color = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        b, g, r = np.median(color[mask.astype(bool)], axis=0)
        metrics["ink"] = "blue" if b - r > 25 else "black"
    picks = []
    for i, (a, b, left, right) in enumerate(rows):
        pad = max(3, (b - a) // 6)
        if wide:
            # Density identifies only the body of cursive letters. Keep ascenders
            # and descenders up to the midway point between adjacent lines.
            top = (rows[i - 1][1] + a) // 2 if i else 0
            end = (b + rows[i + 1][0]) // 2 if i + 1 < len(rows) else h
            crop = gray[max(top, a - 2 * (b - a)) : min(end, b + 2 * (b - a))]
        elif training_crops:
            # Density often misses the tops of loops and the ends of descenders.
            # Keep more context for tracing without including adjacent line bodies.
            pad = max(pad, (b - a) // 2)
            top = (rows[i - 1][1] + a) // 2 if i else 0
            end = (b + rows[i + 1][0]) // 2 if i + 1 < len(rows) else h
            crop = gray[
                max(a - pad, top) : min(b + pad, end), max(0, left - pad) : right + pad
            ]
        else:
            crop = gray[max(a - pad, 0) : b + pad, max(0, left - pad) : right + pad]
        ratio = crop.shape[1] / crop.shape[0]
        if 3 <= ratio <= 65:
            # Favour continuous writing over isolated numbers, borders and fractions.
            coverage = np.mean(mask[a:b, left:right].any(0))
            picks.append(
                (
                    coverage * min(right - left, w * 0.75) / (1 + abs(ratio - 15) / 30),
                    a,
                    crop,
                )
            )
    if not picks:
        raise ValueError(
            "Строки слишком короткие или сливаются. Загрузите более чёткий снимок."
        )
    return [crop for _, _, crop in sorted(picks, key=lambda p: -p[0])], metrics


def extract(data):
    crops, layout = scan(data)
    return crops[0], layout


@cache
def pen_model():
    from scrawler.site_model import SiteModel

    return SiteModel()


@cache
def tracer():
    from scrawler_trace import Tracer

    return Tracer(str(MODEL / "trace/weights"), device="cpu")


def trace_crop(crop):
    from make_ref import to_ref
    from scrawler_trace import strokes_of

    result = tracer().trace_image(crop, erase_neighbours=True)
    strokes = [result["px"][i : j + 1] for i, j in strokes_of(result["pen"])]
    if len(result["px"]) < 90 or np.ptp(result["px"][:, 1]) < 4:
        raise ValueError(
            "Мало штрихов. Попробуйте другую строку без формул и зачёркиваний."
        )
    ref = to_ref(strokes)
    if not 80 <= len(ref) <= 5000:
        raise ValueError("Неподходящая длина строки")
    return ref


def trace_page(data, limit=4):
    crops, layout = scan(data)
    samples = []
    for crop in crops[:7]:
        try:
            ref = trace_crop(crop)
        except (ValueError, SystemExit):
            continue
        text = pen_model().read(ref)
        letters = len(re.findall(r"[а-яёА-ЯЁ]", text))
        score = letters + min(letters / max(len(text), 1), 0.85) * 14
        samples.append((score, ref, text, crop))
        if len(samples) >= limit:
            break
    if not samples:
        raise ValueError("Слишком мало штрихов. Нужна читаемая строка.")
    samples.sort(key=lambda t: -t[0])
    layout.update(
        traces=len(samples),
        readings=[s[2] for s in samples],
        nib=[nib.measure(s[3]) for s in samples],
    )
    return (
        [s[1] for s in samples],
        layout,
        cv2.imencode(".jpg", samples[0][3])[1].tobytes(),
    )


def trace(data):
    refs, layout, crop = trace_page(data)
    return refs[0], layout, crop


def arrange(
    lines,
    margin=145,
    pitch=90,
    top=35,
    height=None,
    indent=42,
    centered=True,
    right=48,
    underline=True,
    answer_line=True,
):
    """Position normalized strokes, leaving room for descenders and stacked fractions."""
    pages, bottom = [[]], top
    baseline = 0
    for label, strokes in lines:
        if not label:
            bottom += pitch * 0.55
            continue
        title = label.lower() in ("домашняя работа", "домашнее задание", "дз")
        formula = label.startswith("$")
        a = np.concatenate(strokes)
        low, high = a.min(axis=0), a.max(axis=0)
        x = margin + (indent if formula else 0)
        size = min(
            height or pitch * 0.265,
            (W - x - right) / max(1, high[0] - low[0]),
            500 / max(1, high[1] - low[1]),
        )
        width = (high[0] - low[0]) * size
        if title and centered:
            x = (W - width) / 2
        y = (
            max(baseline + pitch, bottom + pitch * 0.14 - low[1] * size)
            if pages[-1]
            else top - low[1] * size
        )
        if y + high[1] * size > H - 64 and pages[-1]:
            pages.append([])
            y = top - low[1] * size
        y = np.ceil(y)
        for stroke in strokes:
            points = (np.asarray(stroke) - [low[0], 0]) * size + [x, y]
            pages[-1].append(points.round(2).tolist())
        baseline = y
        bottom = y + high[1] * size
        if (title and underline) or (answer_line and label.lower().startswith("ответ")):
            length = width if title else min(width, 120)
            v = bottom + 10
            pages[-1].append(
                [
                    [x - 4, v],
                    [x + length * 0.32, v - 3],
                    [x + length * 0.77, v - 1],
                    [x + length + 5, v - 2],
                ]
            )
            bottom = v + 10
    return pages


@cache
def networks():
    from scrawler.style_encoder import load_style_net
    from scrawler.text_model import TextModel

    return TextModel(), load_style_net()


def generate(solution, refs, progress, seed, layout=None):
    import torch
    from scrawler.common import DEFAULT_REF
    from scrawler.formula import FormulaWriter, X_HEIGHT_EM, to_points
    from . import formulas

    solution = formulas.normalize(solution)
    from scrawler.style_encoder import style_vector
    from write_pages import wrap, kind_of, in_x_heights, x_height, absolute

    if not 1 <= len(solution.strip()) <= 5000 or any(
        s.count("$") % 2 for s in solution.splitlines()
    ):
        raise ValueError(
            "Проверьте текст. До 5000 знаков, каждую формулу заключите в $…$ на одной строке."
        )
    if re.search(
        r"\\(?:def|gdef|newcommand|require|href|include|html|unicode|style|class|csname|let|expandafter)",
        solution,
    ):
        raise ValueError("Используйте обычные математические команды LaTeX.")
    layout = layout or {}
    wrap_width = int(np.clip(39 * 23 / layout.get("height", 23), 28, 65))
    items = []
    for row in solution.strip().splitlines():
        row = row.strip().removeprefix("# ")
        items.extend(wrap(row, wrap_width) if row else [""])
    if max(map(len, items), default=0) > 200 or len(items) > 150:
        raise ValueError("Разбейте длинные формулы или текст на части.")
    if not any(items):
        raise ValueError("Добавьте текст решения.")
    model, encoder = networks()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = [ref for ref, _ in refs] or [np.load(DEFAULT_REF)]
    embeddings = torch.cat([style_vector(encoder, ref) for ref in samples])
    style = torch.nn.functional.normalize(embeddings.mean(dim=0, keepdim=True), dim=-1)

    class StandardFormula(formulas.CheckedLayout, FormulaWriter):
        pass

    writer = StandardFormula(model, samples[0], style)
    writer.boxes = formulas.prepare(
        (i, t)
        for i, row in enumerate(items, 1)
        for t in re.findall(r"\$([^$]+)\$", row)
    )
    rows = {}
    direct = [
        i
        for i, t in enumerate(items)
        if refs and "$" not in t and len(re.findall(r"[а-яёА-ЯЁ]", t)) >= 4
    ]
    indices = [
        i
        for i, t in enumerate(items)
        if t and kind_of(t) != "formula" and i not in direct
    ]
    warnings = []
    if direct:
        # Use actual reference trajectories for prose. Select by legibility then writer similarity.
        net = pen_model()
        exemplars = []
        for j, i in enumerate(direct):
            progress(f"Пишу по образцу · {j + 1} из {len(direct)}")
            k = j % min(3, len(refs))
            if k >= len(exemplars):
                exemplars.append(net.reference(refs[k][0], refs[k][1]))
            result = net.write(items[i], exemplars[k], attempts=3, seed=seed + i)
            pick = result["pick"]
            if result["cer"][pick] > 0.09 or net.clean(items[i]) != items[i]:
                warnings.append(i + 1)
            rows[i] = (np.asarray(result["lines"][pick], np.float32), [], [])
    for start in range(0, len(indices), 8):
        batch = indices[start : start + 8]
        progress(f"Пишу текст · {start + 1}–{start + len(batch)} из {len(indices)}")
        chars = [[c for c in items[i] if c in model.stoi] for i in batch]
        if not all(chars):
            raise ValueError(
                "Есть строка без знакомых модели букв. Формулы заключите в $…$."
            )
        vec = style.repeat(len(batch), 1)
        plan = model.durations(chars, vec)
        sequences = model.sample(chars, plan, model.style(vec))
        for i, seq, tokens, d in zip(batch, sequences, chars, plan):
            rows[i] = (np.asarray(seq, np.float32), tokens, d)
    lines = []
    for i, t in enumerate(items):
        if not t:
            lines.append(("", []))
            continue
        if "$" in t:
            progress(f"Оформляю формулы · строка {i + 1} из {len(items)}")
        if kind_of(t) == "formula":
            paths, missing = writer.compose(t, rng)
            if not paths:
                raise ValueError(f"Проверьте LaTeX в строке {i + 1} — {t[:65]}")
            arr = to_points(paths, 1 / X_HEIGHT_EM)
            xy, pen = arr[:, :2], arr[:, 2]
        else:
            seq, tokens, d = rows[i]
            missing = [c for c in t if c not in model.stoi]
            if "$" in t:
                mixed, missing, replaced = writer.mixed_line(seq, tokens, d, rng)
                if mixed is None or replaced != t.count("$") // 2:
                    raise ValueError(
                        f"Перенесите формулу на отдельную строку — {t[:65]}"
                    )
                height, base = x_height(seq)
                points, pen = absolute(mixed)
                xy = (points - [0, base]) / height
            else:
                xy, pen = in_x_heights(seq)
        if missing:
            warnings.append(i + 1)
        cuts = np.nonzero(pen[:-1] > 0.5)[0] + 1
        lines.append((t, np.split(xy, cuts)))
    return arrange(lines, **layout), sorted(set(warnings))
