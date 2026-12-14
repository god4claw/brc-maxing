"""Whole-word/line diffusion, reference-conditioned stroke refinement and mathematical layout."""

import re
import numpy as np
from . import ink
from .transfer import Profile, slant as slant


def fragment(raw):
    crops, _ = ink.scan(ink.photo(raw))
    result = []
    for crop in crops[:4]:
        try:
            q = ink.trace_crop(crop)
        except (ValueError, SystemExit):
            continue
        result.append((q, ink.pen_model().read(q)))
        if len(result) == 3:
            break
    if not result:
        raise ValueError(
            "Не удалось восстановить штрихи. Выберите строку с несколькими словами."
        )
    return result


def safe(text):
    if (
        not text.strip()
        or len(text) > 5000
        or any(s.count("$") % 2 for s in text.splitlines())
    ):
        raise ValueError("Проверьте длину текста и парные знаки доллара вокруг формул.")
    if re.search(
        r"\\(?:def|gdef|newcommand|require|href|include|html|unicode|style|class|csname|let|expandafter)",
        text,
    ):
        raise ValueError("Используйте обычные математические команды LaTeX.")


def select(refs):
    """Use a single writer, prioritising lines of prose over standalone equations."""
    if not refs:
        raise ValueError("Выберите фрагмент или добавьте свой почерк.")

    def score(p):
        q, s = p
        letters = len(re.findall("[а-яё]", s.lower()))
        return (
            min(letters, 32) + 18 * letters / max(len(s), 1) - 0.012 * abs(len(q) - 700)
        )

    return sorted(refs, key=score, reverse=True)[:5]


def chunks(text):
    for piece in re.split(r"(\$[^\$]+\$)", text):
        if not piece.strip():
            continue
        if piece.startswith("$"):
            yield True, piece[1:-1]
        else:
            piece = piece.strip()
            while piece and piece[0] in ".,:;!?—":
                yield True, ("-" if piece[0] == "—" else piece[0])
                piece = piece[1:].lstrip()
            current = ""
            for word in piece.split():
                if len(current) + len(word) > 33 and current:
                    yield False, current
                    current = ""
                current = (current + " " + word).strip()
            if current:
                yield False, current


def word_gaps(points, pen, text):
    """Only consider empty vertical bands crossed with the nib lifted."""
    count = len(text.split()) - 1
    if count < 1:
        return []
    x = points[:, 0]
    widths = np.minimum.accumulate(x[::-1])[::-1][1:] - np.maximum.accumulate(x)[:-1]
    ids = np.flatnonzero((pen[:-1] > 0.5) & (widths > 0.68) & (widths < 5.5))
    return [(i + 1, widths[i]) for i in ids[widths[ids].argsort()[-count:]]]


def spacing(refs):
    from write_pages import in_x_heights

    gaps = [g for q, s in refs for _, g in word_gaps(*in_x_heights(q), s)]
    if len(gaps) < 3:
        return None
    return float(np.clip(np.median(gaps), 1.0, 2.85))


def space_words(points, pen, text, target):
    if target is None:
        return points
    shifts = np.zeros(len(points))
    for i, gap in word_gaps(points, pen, text):
        shifts[i] = np.clip(0.65 * (target - gap), -0.65, 0.95)
    spaced = points.copy()
    spaced[:, 0] += shifts.cumsum()
    return spaced


class Writer:
    def __init__(self, refs, seed, attempts=4):
        import torch

        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.calls = 0
        self.attempts = attempts
        self.model = ink.pen_model()
        self.refs = select(refs)
        self.spacing = spacing(self.refs)
        self.profile = Profile(self.refs)
        torch.manual_seed(seed)
        codes = [self.model.reference(q, s) for q, s in self.refs]
        self.code = codes[0].copy()
        for name in ("semb", "embedding"):
            self.code[name] = torch.nn.functional.normalize(
                sum(float(w) * c[name] for w, c in zip(self.profile.weights, codes)),
                dim=-1,
            )
        # The extended search uses the scan domain that matches reconstructed photo trajectories.
        self.code["style"] = (
            self.model.net.semb_proj(self.code["semb"]).detach()
            + self.model.net.src_emb[1 if attempts >= 4 else 0][None].detach()
        )
        self.code["spread"] = float(np.median([c["spread"] for c in codes]))
        self.candidates = codes
        self.writer = None
        self.metrics = []

    def sample(self, text):
        if not text or self.model.clean(text) != text:
            raise ValueError(
                f"Проверьте знаки в строке «{text}». Формулы заключайте в одиночные доллары."
            )
        self.calls += 1
        ref = dict(self.code)
        ref["keys"] = self.candidates[self.profile.anchor(text)]["keys"]
        out = self.model.write(
            text, ref, attempts=self.attempts, seed=(self.seed + self.calls) % 2**31
        )
        seq, err, raw, linked = self.profile.choose(self.model, ref, out, text)
        self.metrics.append(
            dict(
                error=err,
                original=float(out["cer"][out["pick"]]),
                fallback=raw,
                linked=linked,
            )
        )
        return seq, err, out

    def prose(self, text):
        from write_pages import in_x_heights

        tiny = len(text) < 4 or text.startswith("№")
        original = text
        seq, err, out = self.sample(text + " тогда получим" if tiny else text)
        if tiny:
            # Give an isolated conjunction context; trim only at a natural pen lift.
            limit = sum(out["durations"][: len(original)])
            gap = out["durations"][len(original)]
            lifts = np.flatnonzero(seq[:-1, 2] > 0.5) + 1
            near = lifts[(lifts >= limit * 0.5) & (lifts < limit + gap + 22)]
            if not len(near):
                raise ValueError(f"Объедините «{original}» с соседним словом.")
            cut = near[np.argmax(seq[near, 0] - 0.008 * np.abs(near - limit))]
            seq = seq[:cut]
        points, pen = in_x_heights(seq)
        points = space_words(points, pen, original, self.spacing)
        if tiny:
            points *= min(1.05, 1.8 / max(0.1, np.ptp(points[:, 1])))
        return np.split(points, np.flatnonzero(pen[:-1] > 0.5) + 1), err > 0

    def part(self, math, text):
        if math:
            from scrawler.formula import X_HEIGHT_EM, FormulaWriter

            if self.writer is None:
                self.writer = FormulaWriter(
                    ink.networks()[0], self.refs[0][0], self.code["semb"]
                )

            paths, missing = self.writer.compose(text, self.rng)
            if not paths or missing:
                raise ValueError(f"Проверьте формулу {text} · {missing}")
            return [np.asarray(p) / X_HEIGHT_EM for p in paths], False
        if text in {".", ",", ":", ";", "!", "?"}:
            return self.part(True, text)
        try:
            return self.prose(text)
        except ValueError as exc:
            if "too long" not in str(exc):
                raise
            if " " not in text:
                raise ValueError("Разбейте слишком длинное слово на части.") from exc
            middle = min(
                (k for k, ch in enumerate(text) if ch == " "),
                key=lambda k: abs(k - len(text) / 2),
            )
            left, a = self.part(False, text[:middle])
            right, b = self.part(False, text[middle + 1 :])
            advance = (
                np.concatenate(left)[:, 0].max()
                - np.concatenate(right)[:, 0].min()
                + 1.3
            )
            return left + [q + [advance, 0] for q in right], a or b


def outline(stroke):
    """Taper a continuous nib at stroke ends. Keep the centreline and original pen lifts."""
    a = np.asarray(stroke, dtype=float)
    a = a[np.r_[True, np.linalg.norm(np.diff(a, axis=0), axis=1) > 0.035]]
    if len(a) == 1:
        angle = np.linspace(0, 2 * np.pi, 12)
        return a + np.stack([np.cos(angle), np.sin(angle)], 1) * 1.01
    if len(a) > 3:
        a[1:-1] = 0.18 * a[:-2] + 0.64 * a[1:-1] + 0.18 * a[2:]
    v = np.gradient(a, axis=0)
    tangent = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 0.001)
    normal = tangent[:, ::-1] * [1, -1]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(a, axis=0), axis=1))]
    taper = np.minimum(np.minimum(d, d[-1] - d) / 3, 1)
    w = (0.73 + 0.16 * tangent[:, 1] + 0.075 * np.abs(tangent[:, 0])) * (
        0.69 + 0.31 * taper
    )
    offset = normal * w[:, None]
    return np.concatenate([a + offset, (a - offset)[::-1]])


def generate(text, refs, progress, seed, attempts=2, on_page=None):
    safe(text)
    writer = Writer(refs, seed, attempts)
    rng = writer.rng
    pages = []
    page = []
    baseline = 55
    bottom = 3
    warnings = []
    rows = text.strip().splitlines()

    def finish():
        nonlocal page, baseline, bottom
        if page:
            if len(pages) >= 10:
                raise ValueError("Разделите работу на части до 10 листов.")
            pages.append(page)
            if on_page and len(pages) <= 2:
                on_page(pages.copy())
        baseline = 36
        bottom = 3
        page = []

    def place(parts, center, indent):
        nonlocal baseline, bottom
        if not parts:
            return
        a = np.concatenate(parts)
        low, high = a.min(0), a.max(0)
        left = rng.uniform(26, 46) + (36 if indent else 0)
        height = min(rng.uniform(9.2, 9.85), (803 - left) / max(1, high[0] - low[0]))
        if center:
            left = (827 - (high[0] - low[0]) * height) / 2 + rng.uniform(-24, 10)
        y = max(baseline, bottom + 1.8 - low[1] * height)
        if y + high[1] * height > 1059 or (center and y > 982):
            finish()
            y = max(baseline, bottom + 1.8 - low[1] * height)
        if y + high[1] * height > 1059 or height < 5.4:
            raise ValueError("Разбейте длинную формулу.")
        for path in parts:
            points = (path - [low[0], 0]) * height + [left, y]
            page.append(outline(points).round(2).tolist())
        bottom = y + high[1] * height
        baseline = max(baseline + 38.3, y + 33)

    for i, raw in enumerate(rows):
        progress(f"Пишу по образцу · {i + 1} из {len(rows)}")
        line = raw.strip()
        if line == "---":
            finish()
            continue
        if not line:
            baseline += 19
            continue
        center = bool(re.fullmatch(r"(?:Задача\s*)?№\s*\d+\.?", line))
        parts = []
        x = 0
        for math, word in chunks(line):
            strokes, warn = writer.part(math, word)
            if warn:
                warnings.append(i + 1)
            a = np.concatenate(strokes)
            if not np.isfinite(a).all():
                raise ValueError("Некорректная траектория.")
            if not math:
                # Avoid normalising a very short text span by the height of an isolated dot.
                cap = min(
                    1.0,
                    3.55 / max(0.01, np.ptp(a[:, 1])),
                    (1.68 * len(word) + 1.4) / max(0.01, np.ptp(a[:, 0])),
                )
                if cap < 1:
                    strokes = [p * cap for p in strokes]
                    a *= cap
            width = np.ptp(a[:, 0])
            gap = 0
            if x:
                if word[0] in ".,:;!?":
                    gap = 0.19
                else:
                    gap = rng.uniform(1.25, 1.92)
                    if writer.spacing is not None:
                        gap += 0.75 * (writer.spacing - 1.585)
            if x + gap + width > 111 and parts:
                place(parts, False, raw.startswith("  "))
                x = 0
                gap = 0
                parts = []
            x += gap
            shift = [x - a[:, 0].min(), rng.uniform(-0.08, 0.08)]
            parts.extend(p + shift for p in strokes)
            x += width
        place(parts, center, raw.startswith("  "))
    finish()
    if not pages or len(pages) > 10:
        raise ValueError("Укажите текст объёмом от 1 до 10 листов.")
    return (
        pages,
        sorted(set(warnings)),
        dict(
            format="outlines",
            engine="stroke-v2",
            attempts=attempts,
            references=len(writer.refs),
            word_gap=writer.spacing,
            segments=len(writer.metrics),
            joined=sum(int(r["linked"]) for r in writer.metrics),
            reverted=sum(int(r["fallback"]) for r in writer.metrics),
        ),
    )
