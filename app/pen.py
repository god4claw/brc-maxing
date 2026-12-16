"""Whole-word/line diffusion, reference-conditioned stroke refinement and mathematical layout."""

import re
import numpy as np
from . import ink, nib, styles, formulas, legibility
from .nib import outline as outline
from .grid import GridFlow, continues
from .rhythm import Hand, fit_sheet
from .transfer import Profile, slant as slant


def fragment(raw):
    crops, _ = ink.scan(ink.photo(raw))
    result = []
    widths = []
    for crop in crops[:4]:
        try:
            q = ink.trace_crop(crop)
        except (ValueError, SystemExit):
            continue
        result.append((q, ink.pen_model().read(q)))
        widths.append(nib.measure(crop))
        if len(result) == 3:
            break
    if not result:
        raise ValueError(
            "Не удалось восстановить штрихи. Выберите строку с несколькими словами."
        )
    return nib.References(result, nib.weight(widths))


MAX_TEXT = 12_000


def safe(text):
    text = formulas.normalize(text)
    if len(text) > MAX_TEXT:
        raise ValueError(f"До {MAX_TEXT} знаков. Разделите работу по задачам.")
    if not text.strip():
        raise ValueError("Добавьте текст решения.")
    for i, line in enumerate(text.splitlines(), 1):
        if line.count("$") % 2 or "$$" in line or re.search(r"\\[()\[\]]", line):
            raise ValueError(
                f"Строка {i} · закройте формулу парой $…$ или вынесите её в отдельный блок."
            )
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

    return nib.References(
        sorted(refs, key=score, reverse=True)[:5], getattr(refs, "weight", 1.0)
    )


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


def preflight(text):
    text = formulas.normalize(text)
    safe(text)
    return formulas.prepare(
        (i, word)
        for i, line in enumerate(text.strip().splitlines(), 1)
        for math, word in chunks(line)
        if math
    )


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
        self.script = getattr(refs, "script", {})
        self.model = None if self.script else ink.pen_model()
        self.writer = None
        self.metrics = []
        if isinstance(refs, styles.Style):
            self.refs = refs
            self.spacing = refs.spacing
            self.profile = refs.profile()
            self.code = (
                dict(semb=refs.state["semb"])
                if self.script
                else refs.condition(self.model)
            )
            self.candidates = None
            return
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

    def _trial(self, text, attempt):
        if self.model is None:
            self.model = ink.pen_model()
            self.code = self.refs.condition(self.model)
        if not text or self.model.clean(text) != text:
            raise ValueError(
                f"Проверьте знаки в строке «{text}». Формулы заключайте в одиночные доллары."
            )
        ref = dict(self.code)
        legibility.limit_spread(self.model, ref, text)
        if self.candidates is not None:
            ref["keys"] = self.candidates[self.profile.anchor(text)]["keys"]
        # A retry cannot shift the random streams of the rest of the document.
        seed = (self.seed + self.calls + attempt * 1000003) % 2**31
        out = self.model.write(
            text, ref, attempts=2 if attempt == 1 else self.attempts, seed=seed
        )
        seq, err, raw, linked = self.profile.choose(self.model, ref, out, text)
        return (
            seq,
            out,
            dict(
                error=err,
                original=float(out["cer"][out["pick"]]),
                fallback=raw,
                linked=linked,
            ),
        )

    def sample(self, text):
        """Single-pass baseline used by the training comparison."""
        self.calls += 1
        seq, out, metric = self._trial(text, 0)
        self.metrics.append(metric)
        return seq, metric["error"], out

    def _proof(self, seq, text, fit=True):
        from scrawler.site_model import _edit_rate
        from write_pages import in_x_heights, x_height

        points, pen = in_x_heights(seq)
        spaced = space_words(points, pen, text, self.spacing) if fit else points
        # Re-read the actual word positions and the smoothed centreline used by outline().
        q = seq.copy()
        q[1:, 0] += np.diff(spaced[:, 0] - points[:, 0]) * x_height(seq)[0]
        xy = q[:, :2].cumsum(axis=0)
        live = (pen[:-2] < 0.5) & (pen[1:-1] < 0.5)
        xy[1:-1] += 0.18 * np.diff(xy, n=2, axis=0) * live[:, None]
        smooth = q.copy()
        smooth[1:, :2] = np.diff(xy, axis=0)
        target = [self.model.stoi[c] for c in text]
        errors = [_edit_rate(target, ids) for ids in self.model._read([q, smooth])]
        if max(errors) and fit and not np.array_equal(points, spaced):
            original = self._proof(seq, text, fit=False)
            if original[2:] < (max(errors), sum(errors)):
                return original
        return spaced, pen, max(errors), sum(errors)

    def prose(self, text):
        if getattr(self, "script", None):
            from .script import render

            result = render(
                self.script,
                text,
                self.spacing,
                self.seed + self.calls + 1,
                self.attempts,
                self.refs.variation,
                flow=self.refs.flow,
                georg=getattr(self.refs, "name", None) == "georg",
            )
            if result is not None:
                score, paths, joins = result
                self.calls += 1
                self.metrics.append(
                    dict(
                        retries=0,
                        repaired=False,
                        linked=False,
                        fallback=False,
                        script=True,
                        joins=joins,
                    )
                )
                return paths, score >= 1.0
        tiny = len(text) < 4 or text.startswith("№")
        prompt = text + " тогда получим" if tiny else text
        self.calls += 1
        best = None
        for attempt in range(3):
            seq, out, metric = self._trial(prompt, attempt)
            if tiny:
                # Compare only the actual word, never the temporary context.
                limit = sum(out["durations"][: len(text)])
                gap = out["durations"][len(text)]
                lifts = np.flatnonzero(seq[:-1, 2] > 0.5) + 1
                near = lifts[(lifts >= limit * 0.5) & (lifts < limit + gap + 22)]
                if not len(near):
                    continue
                cut = near[np.argmax(seq[near, 0] - 0.008 * np.abs(near - limit))]
                seq = seq[:cut]
            points, pen, error, total = self._proof(seq, text)
            noise = legibility.defects(points, pen, text)
            score = (error, total, noise, metric["error"])
            if best is None or score < best[0]:
                best = (score, points, pen, metric, attempt)
            if not error and noise < 1:
                break
        if best is None:
            raise ValueError(f"Объедините «{text}» с соседним словом.")
        score, points, pen, metric, chosen = best
        suspect = score[0] > 0 or score[2] >= 1
        metric.update(
            retries=attempt,
            repaired=bool(chosen and not suspect),
            checked_error=score[0],
        )
        self.metrics.append(metric)
        if tiny:
            cap = 2.5 if any(c.isupper() or c in "бвдруфцщ" for c in text) else 1.8
            points *= min(1.05, cap / max(0.1, np.ptp(points[:, 1])))
        return np.split(points, np.flatnonzero(pen[:-1] > 0.5) + 1), suspect

    def part(self, math, text):
        if math:
            from scrawler.formula import X_HEIGHT_EM, FormulaWriter
            from scrawler.common import DEVICE

            if self.writer is None:

                class StandardFormula(formulas.CheckedLayout, FormulaWriter):
                    pass

                composer = StandardFormula
                if isinstance(self.refs, styles.Style) and self.refs.name == "georg":
                    from .style_math import GeorgFormula

                    composer = GeorgFormula
                self.writer = composer(
                    ink.networks()[0],
                    [] if isinstance(self.refs, styles.Style) else self.refs[0][0],
                    self.code["semb"].to(DEVICE),
                )

                if isinstance(self.refs, styles.Style):
                    self.writer.curves = self.refs.curves
                self.writer.boxes = getattr(self, "boxes", {})
            paths, missing = self.writer.compose(text, self.rng)
            if not paths or missing:
                raise ValueError(f"Проверьте формулу {text} · {missing}")
            return [np.asarray(p) / X_HEIGHT_EM for p in paths], False
        if text in {".", ",", ":", ";", "!", "?"}:
            return self.part(True, text)
        heading = re.fullmatch(r"(Задача\s*)?№\s*(\d+)(\.?)", text)
        if heading:
            title, digits, dot = heading.groups()
            paths, warn = self.prose(title.strip()) if title else ([], False)
            x = max((a[:, 0].max() for a in paths), default=-1.25) + 1.25
            # Write the numero sign independently of the word model, which
            # regularly reads its own tilde as №.
            theta = np.linspace(0, 2 * np.pi, 20)
            sign = [
                np.array(
                    [
                        [0, 0],
                        [0.04, -0.78],
                        [0.01, -1.55],
                        [0.23, -1.19],
                        [0.71, -0.51],
                        [1, -0.04],
                        [1.04, -0.65],
                        [1.02, -1.64],
                    ]
                ),
                np.stack(
                    [1.51 + 0.26 * np.cos(theta), -1.10 + 0.30 * np.sin(theta)], 1
                ),
                np.array([[1.25, -0.53], [1.79, -0.56]]),
            ]
            paths.extend(p + [x, 0] for p in sign)
            number, _ = self.part(True, digits)
            offset = x + 2.25 - min(p[:, 0].min() for p in number)
            paths.extend(p + [offset, 0] for p in number)
            if dot:
                paths.append(np.array([[max(p[:, 0].max() for p in paths) + 0.28, 0]]))
            return paths, warn
        if getattr(self, "script", None) and " " in text:
            from .script import supported

            words = text.split()
            direct = [supported(self.script, w) for w in words]
            if any(direct) and not all(direct):
                # An unsupported token should not send the surrounding
                # Cyrillic back through diffusion.
                result = []
                x = 0.0
                warn = False
                for word in words:
                    block, issue = self.part(False, word)
                    low, high = (
                        np.concatenate(block)[:, 0].min(),
                        np.concatenate(block)[:, 0].max(),
                    )
                    result.extend(p + [x - low, 0.0] for p in block)
                    x += high - low + self.spacing
                    warn |= issue
                return result, warn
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


def fit_last_row(page, spans, row):
    """Use spare leading before a hard break, keeping every letter at its original scale."""
    if len(spans) < 3 or not row:
        return False
    # The incoming row starts at its intended position, just beyond the page.
    groups = [page[s["start"] : s["end"]] for s in spans] + [row]
    ys = [np.concatenate(group)[:, 1] for group in groups]
    excess = ys[-1].max() - 1059
    if excess <= 0:
        return True
    spare = np.maximum(0, [b.min() - a.max() - 4.0 for a, b in zip(ys, ys[1:])])
    if excess > 48 or excess > spare.sum():
        return False
    # Distribute the change across gaps without moving the first row or changing x.
    for group, shift in zip(groups[1:], np.cumsum(spare) * excess / spare.sum()):
        for path in group:
            for pt in path:
                pt[1] = round(float(pt[1] - shift), 2)
    return True


def tokens(line, separate):
    for math, text in chunks(line):
        if not separate or math:
            yield math, text
        else:
            yield from ((False, w) for w in text.split())


def density(rows, start):
    """Leave room for descenders on deliberately packed sheets."""
    count = 0.0
    for row in rows[start:]:
        if row.strip() == "---":
            break
        count += 1 if row.strip() else 0.5
        if count > 27:
            return 1.0, 1059
    return min(1.0, 21.6 / max(1.0, count - 1)), 1390


def generate(text, refs, progress, seed, attempts=2, on_page=None, *, paper=None):
    text = formulas.normalize(text)
    boxes = preflight(text)
    writer = Writer(refs, seed, attempts)
    writer.boxes = boxes
    weight = getattr(refs, "weight", 1.0)
    rng = writer.rng
    pages = []
    page = []
    rhythm = getattr(refs, "rhythm", None)
    hand = Hand(rhythm, seed) if rhythm else None
    grid = GridFlow(hand, seed) if hand and paper == "grid" else None
    baseline = hand.top if hand else 55
    bottom = 3
    warnings = []
    proof_rows = []
    rows = text.strip().splitlines()

    factor, limit = density(rows, 0) if hand else (1.0, 1059)
    heights = []

    def finish(start):
        nonlocal page, baseline, bottom, factor, limit
        if page:
            if len(pages) >= 10:
                raise ValueError("Разделите работу на части до 10 листов.")
            if hand:
                spans = proof_rows[-len(heights) :]
                scale = fit_sheet(page, spans, grid=bool(grid))
                warnings.extend(
                    s["line"] for s, h in zip(spans, heights) if h * scale < 7
                )
                heights.clear()
            pages.append(page)
            if on_page and len(pages) <= 2:
                on_page(pages.copy())
        baseline = 36
        if hand:
            hand.new_page()
            baseline = hand.top
            factor, limit = density(rows, start)
        bottom = 3
        page = []

    def place(parts, center, indent, final=False, proof=None):
        nonlocal baseline, bottom
        if not parts:
            return
        a = np.concatenate(parts)
        low, high = a.min(0), a.max(0)
        width = high[0] - low[0]
        if hand:
            original = parts
            left, height, pitch, slope = hand.row(center, indent, width, factor)
            if grid:
                slope *= 1.35
                # Long lines end near the margin, never at one fixed column.
                edge = grid.rng.uniform(778, 804)
                height = min(height, (edge - left) / max(1, width))
            # Tilt the entire row together, including limits and fraction bars.
            parts = [p @ np.array([[1.0, slope], [0.0, 1.0]]) for p in parts]
            a = np.concatenate(parts)
            low, high = a.min(0), a.max(0)
        else:
            left = rng.uniform(26, 46) + (36 if indent else 0)
            height = min(rng.uniform(9.2, 9.85), (803 - left) / max(1, width))
            if center:
                left = (827 - width * height) / 2 + rng.uniform(-24, 10)
        y = max(baseline, bottom + 2.8 - low[1] * height)
        if height < 5.4:
            raise ValueError("Разбейте длинную формулу.")
        # A compressed row needs a finer pen to keep the counters of letters open.
        scale = weight * np.clip(height / 9.45, 0.76, 1.02)

        if hand:
            scale = weight * np.clip(height / 9.9, 0.76, 1.55)

        def pressure(path):
            if not hand:
                return scale
            # A slow change of pressure along the line, without extra strokes.
            phase = path[0, 0] * 0.64 + i * 1.7 + left * 0.1
            return scale * (1 + 0.068 * np.sin(phase))

        def contours(y):
            return [
                outline((path - [low[0], 0]) * height + [left, y], pressure(path))
                .round(2)
                .tolist()
                for path in parts
            ]

        ink_row = contours(y)
        if y + high[1] * height > limit or (center and y > limit - 77):
            spans = [s for s in proof_rows if s["page"] == len(pages) + 1]
            if hand or not (
                final and not center and fit_last_row(page, spans, ink_row)
            ):
                if not page:
                    raise ValueError("Разбейте длинную формулу.")
                finish(i)
                if hand:
                    return place(original, center, indent, final, proof)
                y = max(baseline, bottom + 2.8 - low[1] * height)
                if y + high[1] * height > 1059:
                    raise ValueError("Разбейте длинную формулу.")
                ink_row = contours(y)
        source_line = proof["lines"][0] if proof else i + 1
        if height < 7 or y + low[1] * height < 1:
            warnings.append(source_line)
        if proof:
            # Convert the gaps once, using the final fitted row height.
            proof["spaces"] = [(idx, gap * height) for idx, gap in proof["spaces"]]
        proof_rows.append(
            dict(
                line=source_line,
                **(proof or {}),
                page=len(pages) + 1,
                start=len(page),
                end=len(page) + len(parts),
            )
        )
        page.extend(ink_row)
        bottom = y + high[1] * height
        if hand:
            heights.append(height)
            baseline = max(baseline + pitch, y + 30)
        else:
            baseline = max(baseline + 38.3, y + 33)

    for i, raw in enumerate(rows):
        progress(f"Пишу по образцу · {i + 1} из {len(rows)}")
        line = raw.strip()
        if line == "---":
            finish(i + 1)
            continue
        if not line:
            baseline += grid.blank() if grid else 19
            continue
        center = bool(re.fullmatch(r"(?:Задача\s*)?№\s*\d+\.?", line))
        if grid and center and page and rows[i - 1].strip():
            baseline += grid.blank()
        tail = line
        parts = []
        x = 0
        previous = None
        indent = raw.startswith("  ") or bool(
            hand and re.fullmatch(r"\$[^$]+\$[.,]?", line)
        )
        for math, word in tokens(line, hand and not center):
            try:
                strokes, warn = writer.part(math, word)
            except ValueError as exc:
                raise ValueError(f"Строка {i + 1} · {exc}") from exc
            if warn:
                warnings.append(i + 1)
            if (
                hand
                and not math
                and all(c in writer.script for c in word.strip(".,:;!?"))
            ):
                strokes = hand.word(strokes, math, word)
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
            if grid and not center:
                tail = grid.push(
                    strokes, a, math, word, i + 1, tail, baseline * factor / 1070
                )
                if grid.ready(factor):
                    chunk, proof = grid.take(wrap=True)
                    place(chunk, False, indent, proof=proof)
                continue
            width = np.ptp(a[:, 0])
            gap = 0
            attached = not math and bool(re.match(r"^-[а-яёА-ЯЁ]", word))
            if x:
                if word[0] in ".,:;!?" or attached:
                    gap = 0.19
                elif hand:
                    gap = hand.gap(previous, (math, word), baseline * factor / 1070)
                else:
                    gap = rng.uniform(1.25, 1.92)
                    if writer.spacing is not None:
                        gap += 0.75 * (writer.spacing - 1.585)
            # Keep punctuation attached and avoid squeezing whole lines into dense ink.
            if (
                x + gap + width > (79 if hand else 96)
                and parts
                and not attached
                and word[0] not in ".,:;!?"
            ):
                place(parts, False, indent)
                x = 0
                gap = 0
                parts = []
            x += gap
            shift = [x - a[:, 0].min(), rng.uniform(-0.08, 0.08)]
            parts.extend(p + shift for p in strokes)
            x += width
            if word not in ".,:;!?" or previous is None:
                previous = (math, word)
        if grid and not center:
            if i + 1 < len(rows) and continues(raw, rows[i + 1]):
                continue
            if grid.pending:
                chunk, proof = grid.take()
                place(chunk, False, indent, proof=proof)
            continue
        next_line = next((t.strip() for t in rows[i + 1 :] if t.strip()), "")
        place(parts, center, indent, final=next_line in ("", "---"))
    finish(len(rows))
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
            word_gap=rhythm.ordinary[0] / rhythm.height[0] if hand else writer.spacing,
            pen_weight=weight,
            segments=len(writer.metrics),
            scripted=sum(int(r.get("script", False)) for r in writer.metrics),
            pen_joins=sum(r.get("joins", 0) for r in writer.metrics),
            retries=sum(r["retries"] for r in writer.metrics),
            repaired=sum(int(r["repaired"]) for r in writer.metrics),
            proof_rows=proof_rows,
            joined=sum(int(r["linked"]) for r in writer.metrics),
            reverted=sum(int(r["fallback"]) for r in writer.metrics),
        ),
    )
