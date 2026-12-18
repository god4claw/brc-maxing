"""Constrain contextual corrections to smooth, legible letter bodies."""

import re

import numpy as np

from . import script


def deformation(source, shift):
    """Fit one bounded transform per glyph so nearby parts cannot cross independently."""
    centered = source - source.mean(0)
    # Regularize nearly straight letters. Never apply the offset of one point
    # to another atlas, whose strokes need not even have the same topology.
    gram = centered.T @ centered
    coef = np.linalg.solve(gram + 0.6 * np.eye(2), centered.T @ shift)
    return np.clip(coef, -0.075, 0.075)


def body(style, word, i, shifts, rng, level):
    c = word[i]
    atlas = style.body_script[c]
    tilt, _, pace, _, _ = style.calibration
    source = np.vstack(style.script[c])
    adjusted = style.offsets.apply(
        style.script[c], word[i - 1] if i else "", c, word[i + 1 : i + 2]
    )
    delta = np.vstack(adjusted) - source
    if shifts is not None:
        delta += shifts[i, : len(source)]
    correction = deformation(source, delta)
    paths = script.glyph(atlas, rng, tilt, pace, level, variation=0.46, jitter=False)
    for p in paths:
        p += (p - [0.5, -0.5]) @ correction
    return paths


def join(line, target):
    """Leave a pen lift if the next stroke would require retracing or a tall hook."""
    p = line[-1]
    dx, dy = target - p
    if not (0.055 < dx < 0.53 and -0.56 < dy < 0.16 and -0.5 < p[1] < 0.18):
        return line
    v = p - line[-min(4, len(line))]
    if v[0] <= 0:
        return line
    rise = np.clip(v[1] / v[0], -1, 0.4)
    t = np.linspace(0, 1, 9)[1:, None]
    # Cubic Hermite with monotone x, tangent matched to the left.
    slope = rise * dx
    y = dy * t * t * (2 - t) + slope * t * (1 - t) ** 2
    return np.vstack([line, p + np.hstack([dx * t, y])])


def unpack_gestures(data, atlas, *, max_run=3):
    """Load bounded subword centre lines from a private, weights-only profile."""
    import torch

    if not atlas or not isinstance(data, dict) or not 1 <= len(data) <= 1024:
        raise ValueError("Повреждён набор связок.")
    bank = {}
    for key, entries in data.items():
        if (
            not isinstance(key, str)
            or not 1 <= len(key) <= max_run
            or not all(c in atlas and c.isalpha() for c in key)
            or not isinstance(entries, list)
            or not 1 <= len(entries) <= 32
        ):
            raise ValueError("Неверная подпись связки.")
        bank[key] = []
        for t in entries:
            if (
                not isinstance(t, torch.Tensor)
                or t.dtype != torch.float32
                or t.ndim != 2
                or t.shape[1] != 3
                or not 2 <= len(t) <= 768
                or not t.isfinite().all()
                or t.abs().max() > 8
            ):
                raise ValueError("Повреждена траектория связки.")
            a = t.numpy()
            if a[0, 0] != 1 or not np.isin(a[:, 0], [0, 1]).all():
                raise ValueError("Неверное начало штриха.")
            strokes = np.split(a[:, 1:], np.flatnonzero(a[:, 0])[1:])
            if any(
                len(p) < 2 or np.linalg.norm(np.diff(p, axis=0), axis=1).max() > 0.4
                for p in strokes
            ):
                raise ValueError("Разрыв в штрихе.")
            bank[key].append(strokes)
    return bank


def pick_piece(bank, word, i, rng):
    # Reuse a short motion in context, never a complete multi-letter word.
    for n in (3, 2, 1):
        if i + n > len(word) or (n > 1 and n == len(word)):
            continue
        choices = bank.get(word[i : i + n])
        if choices and rng.random() < (0.61 if n == 1 else 0.78):
            return n, choices[rng.integers(len(choices))]
    return 1, None


def bend(piece, level, rng):
    # All letters within a connected gesture share the same transformation.
    dx, dy, lean = rng.normal(size=3).clip(-1.6, 1.6)
    result = []
    for line in piece:
        x, y = line.T
        result.append(
            np.column_stack(
                [x * (1 + 0.052 * dx) + 0.044 * lean * y, y * (1 + 0.05 * dy) + level]
            )
        )
    return result


def compose(style, word, seed, shifts, gaps, cadence=None, word_motion=None):
    rng = np.random.default_rng(seed)
    paths = []
    end = level = 0.0
    previous = ""
    previous_points = None
    joins = 0
    bank = getattr(style, "gestures", None)
    fields = getattr(style, "variation_fields", None)
    if fields is not None:
        shape_rng = np.random.default_rng([seed, 29171])
    motion = getattr(style, "motion", None)
    if motion is not None:
        plan, transitions = motion.plan(bank, word, np.random.default_rng([seed, 9753]))
    i = 0
    while i < len(word):
        c = word[i]
        level = 0.64 * level + rng.normal(0, 0.042 if bank else 0.036)
        if motion is not None:
            n, piece = plan[i]
        else:
            n, piece = pick_piece(bank, word, i, rng) if bank else (1, None)
        letter = (
            bend(piece, level, rng)
            if piece is not None
            else body(style, word, i, shifts, rng, level)
        )
        if fields is not None:
            letter = fields.apply(letter, word[i : i + n], shape_rng)
        if word_motion is not None:
            letter = word_motion.letter(letter, i, word[i : i + n])
        points = np.vstack(letter)
        gap = rng.uniform(0.012, 0.077)
        if gaps is not None and i:
            gap += gaps[i - 1]
        link = (
            previous
            and previous in "абвгдеиклмнопрсчшщьыяСДИП"
            and c.islower()
            and c not in "тхж"
        )
        if motion is not None and previous:
            link = transitions[i, 6] > 0.45 and c.islower() and previous not in "йё"
            if link:
                gap -= 0.16
            else:
                gap += 0.064
        elif link:
            gap -= 0.155 if bank else 0.115
        if previous:
            gap = max(
                gap,
                (0.035 if motion is not None and link else 0.048 if bank else 0.105)
                - script.clearance(previous_points, points),
            )
        if bank and previous and c in "чишщц":
            # Keep two adjacent high shoulders from merging above the x-height.
            high_left = previous_points[previous_points[:, 1] < -0.62, 0]
            high_right = points[points[:, 1] < -0.62, 0]
            if len(high_left) and len(high_right):
                inset = (
                    previous_points[:, 0].max()
                    - high_left.max()
                    + high_right.min()
                    - points[:, 0].min()
                )
                gap = max(gap, 0.21 - inset)
        x = end + gap - points[:, 0].min()
        for p in letter:
            p[:, 0] += x
        if motion is not None and link:
            from .motion import flow_stitch, stitch

            if motion.bridges:
                goal = motion.bridges.get(word[i - 1 : i + 1], motion.bridges["*"])
                result = flow_stitch(paths[-1], letter[0], goal)
                if result is not None:
                    unified, shift = result
                    for p in letter:
                        p += shift
                    x += shift[0]
                    points[:, 1] += shift[1]
                else:
                    unified = stitch(paths[-1], letter[0])
            else:
                unified = stitch(paths[-1], letter[0])
            if unified is not None:
                paths[-1] = unified
                letter = letter[1:]
                joins += 1
                link = False
            elif c in "жтх" or previous in "жтх":
                link = False
        if link:
            # Exclude accents and crossbars. Join on the lower left contour.
            rim = letter[0]
            options = rim[(rim[:, 1] > -0.65) & (rim[:, 1] < 0.04)]
            if len(options):
                aim = paths[-1][-1] + [0.16, -0.20]
                target = options[np.argmin(np.linalg.norm(options - aim, axis=1))]
                result = join(paths[-1], target)
                joins += int(result is not paths[-1])
                paths[-1] = result
        paths.extend(letter)
        previous_points = points
        end = points[:, 0].max() + x
        previous = word[i + n - 1]
        i += n
    width, height, lean, drift, phase = rng.normal(size=5).clip(-1.6, 1.6)
    descent = motion.descent(word) if motion is not None and cadence is not None else 0
    for p in paths:
        x, y = p.T.copy()
        if cadence is not None:
            if descent:
                # Monotone map with unit slope at the baseline. Both sides
                # of a loop follow the same curve, even across a pen lift.
                below = np.maximum(y, 0)
                y += descent * below**2 / (below + 0.12)
            # One observed combination of aspect, slant and baseline per word,
            # shared by all candidates. Do not shift individual points.
            sx, sy, shear, slope = cadence
            p[:, 0] = sx * x + shear * y
            p[:, 1] = sy * y + slope * (x - end * 0.5)
            continue
        p[:, 0] = x * (1 + 0.052 * width) - (0.085 if bank else 0.055) * lean * y
        p[:, 1] = (
            y * (1 + 0.054 * height)
            + 0.011 * drift * x
            + (0.043 if bank else 0.033) * np.cos(1.7 * x + phase)
        )
    return paths, joins


def render(style, text, seed, attempts, *, history=None, word_motion=None):
    """Keep punctuation and hyphenated words on the same constrained path."""
    runs = re.findall(r"[А-Яа-яЁё]+|\s+|[^А-Яа-яЁё\s]+", text)
    paths = []
    level = 0.0
    score = 0.0
    count = 0
    start = 0
    for index, run in enumerate(runs):
        segment = word_motion.segment(start, start + len(run)) if word_motion else None
        start += len(run)
        if run.isspace():
            level += style.spacing * len(run)
            continue
        key = seed + 1699 * index
        if re.fullmatch(r"[А-Яа-яЁё]+", run):
            shifts, gaps = style.word_model.predict(style, run, key)
            reader = getattr(style, "ink_reader", None)
            rank = reader is not None and attempts > 1 and reader.supports(run)
            repeated = history is not None and run in history.seen
            cadence = None
            motion = getattr(style, "motion", None)
            if motion is not None and motion.cadence is not None:
                cadence = motion.word_cadence(
                    key, getattr(history, "seed", None), run, repeated=repeated
                )
            clean = []
            best = None
            # Retry a near copy or a full batch rejected for stray ink.
            # Use an independent stream so the next word and preview cannot drift.
            retry_rejected = cadence is not None and attempts > 1
            batches = 2 if repeated or retry_rejected else 1
            if repeated and retry_rejected and getattr(motion, "bridges", None):
                # Longer proofs often repeat short words dozens of times. Only
                # expand the search for a near duplicate, keeping the fixed
                # document posture and all earlier readable candidates.
                batches = 4
            for batch in range(batches):
                if batch >= 2:
                    cadence = motion.word_cadence(
                        key + batch * 104729, history.seed, run, repeated=True
                    )
                for retry in range(max(1, attempts)):
                    candidate, joins = compose(
                        style,
                        run,
                        key + retry * 571 + batch * 104729,
                        shifts,
                        gaps,
                        cadence,
                        word_motion=segment,
                    )
                    noise = script.evaluate(candidate, run)
                    if best is None or noise < best[0]:
                        best = noise, candidate, joins
                    if noise < 1:
                        clean.append((noise, candidate, joins))
                        if len(clean) >= 6 * (batch + 1) or not (rank or repeated):
                            break
                if not clean:
                    continue
                pairs = getattr(style, "word_pairs", None)
                original_count = len(clean)
                use_pairs = (
                    rank
                    and batch == 0
                    and pairs is not None
                    and run in pairs.words
                    and original_count > 1
                )
                if use_pairs:
                    pairs.extend(run, key, cadence, clean)
                groups = [p for _, p, _ in clean]
                losses = (
                    reader.losses(run, groups)
                    if rank and len(clean) > 1
                    else np.array([s for s, _, _ in clean])
                )
                reading = losses
                # Ranking every repetition against the same envelope suppresses
                # natural variation. Keep the reading and continuity checks on.
                if (
                    rank
                    and not repeated
                    and len(clean) > 1
                    and getattr(reader, "density", None)
                ):
                    from .ink_reader import density_cost

                    losses = losses + density_cost(reader.density, run, groups)
                if use_pairs and not repeated and len(clean) > original_count:
                    losses = pairs.adjust(run, groups, losses, reading, original_count)
                idx = (
                    history.choose(
                        run,
                        groups,
                        losses,
                        allow_retry=repeated and batch + 1 < batches,
                    )
                    if history is not None
                    else int(np.argmin(losses))
                )
                if idx is not None:
                    best = clean[idx]
                    break
            severity, block, joins = best
        else:
            result = script.render(
                style.script, run, style.spacing, key, max(1, attempts), motion=segment
            )
            if result is None:
                return None
            severity, block, joins = result
        score = max(score, severity)
        count += joins
        if not paths:
            paths.extend(block)
        else:
            gap = 0.0 if runs[index - 1].isspace() else 0.25
            x = level + gap - min(p[:, 0].min() for p in block)
            paths.extend(p + [x, 0] for p in block)
        level = max(p[:, 0].max() for p in paths[-len(block) :])
    return score, paths, count
