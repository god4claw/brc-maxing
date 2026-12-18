"""Decode word-conditioned control points. The personal bank stays on the device."""

import numpy as np
from . import script


def calibration(tensor):
    """Tilt, advance correction, width ratio, context strength and stroke variation."""
    if tensor is None:
        return (0.085, 0.0, 1.0, 0.24, 1.0)
    if tensor.shape == (5,) and tensor.is_floating_point():
        tilt, gap, pace, mix, variation = tensor.tolist()
        if (
            -0.3 <= tilt <= 0.4
            and -0.08 <= gap <= 0.25
            and 0.7 <= pace <= 1.3
            and 0 <= mix <= 0.75
            and 0.35 <= variation <= 1.3
        ):
            return tilt, gap, pace, mix, variation
    raise ValueError("Повреждены параметры наклона и интервалов.")


def decode(atlas, forms):
    bank = {}
    for word, tensor in forms.items():
        if not word or not word.isalpha() or not all(c in atlas for c in word):
            raise ValueError("Повреждён словарь соединений.")
        lengths = [len(line) for c in word for line in atlas[c]]
        if (
            tensor.ndim != 3
            or tensor.shape[1:] != (sum(lengths), 2)
            or not 1 <= len(tensor) <= 64
            or not tensor.isfinite().all()
            or tensor.abs().max() > 80
        ):
            raise ValueError("Повреждены параметры соединений.")
        bank[word] = [np.split(a, np.cumsum(lengths)[:-1]) for a in tensor.numpy()]
    return bank


def contexts(atlas, forms):
    lookup = {}
    for word, samples in forms.items():
        for sample in samples:
            cursor = 0
            for i, c in enumerate(word):
                n = len(atlas[c])
                left, right = word[i - 1] if i else "", word[i + 1 : i + 2]
                for key in [(left, c, right), (left, c, None), (None, c, right)]:
                    lookup.setdefault(key, []).append(sample[cursor : cursor + n])
                cursor += n
    return lookup


class StrokeOffsets:
    """Corrections in page axes, indexed by adjacent characters and atlas point."""

    def __init__(self, tensor, script_rows, atlas, calibration):
        if script_rows is None or not atlas:
            raise ValueError("Для поправок нужен набор букв.")
        count = len(atlas) + 1
        if (
            not isinstance(tensor, np.ndarray)
            or tensor.shape != (1 + 2 * count, len(script_rows), 2)
            or tensor.dtype != np.float32
            or not np.isfinite(tensor).all()
            or np.abs(tensor[0]).max() > 0.231
            or np.abs(tensor[1:]).max() > 0.086
        ):
            raise ValueError("Повреждены поправки к траекториям.")
        self.base = tensor[0]
        self.left, self.right = np.split(tensor[1:], 2)
        self.ids = {c: i + 1 for i, c in enumerate(sorted(atlas))}
        self.tilt, _, self.pace, _, _ = calibration
        self.index = {}
        self.bounds = {}
        for c, strokes in atlas.items():
            self.index[c] = np.flatnonzero(script_rows[:, 0] == ord(c))
            points = np.concatenate(strokes)
            x = points[:, 0] * self.pace - self.tilt * points[:, 1]
            self.bounds[c] = (x.min(), np.ptp(x))

    def apply(self, stem, before, c, after):
        idx = self.index[c]
        d = (
            self.base[idx]
            + self.left[self.ids.get(before, 0), idx]
            + self.right[self.ids.get(after, 0), idx]
        )
        # Undo the nominal shear and scale before the per-letter transform.
        dx = (d[:, 0] + self.tilt * d[:, 1]) / self.pace
        points = np.concatenate(stem) + np.column_stack((dx, d[:, 1]))
        return np.split(points, np.cumsum(list(map(len, stem)))[:-1])


def generate(style, text, seed, attempts, *, allow_word=True, history=None, motion=None):
    rng = np.random.default_rng(seed)
    word = text.rstrip(".,:;!?")
    ending = text[len(word) :]
    if not word or not script.supported(style.script, text):
        return None
    tilt, advance, pace, strength, variation = style.calibration
    adapter = getattr(style, "word_model", None) if allow_word else None
    if (
        adapter is not None
        and getattr(style, "body_script", None)
        and any("А" <= c <= "я" or c in "ёЁ" for c in word)
    ):
        from .letter_flow import render

        return render(style, text, seed, attempts, history=history, word_motion=motion)
    shifts, gaps = (
        adapter.predict(style, word, seed) if adapter is not None else (None, None)
    )
    if shifts is not None:
        from .word_model import bridge

        local_rng = np.random.default_rng(seed + 127)
        variation = 0.68
    samples = style.forms.get(word, [])
    sample = samples[rng.integers(len(samples))] if samples else None
    paths = []
    cursor = 0
    end = level = 0.0
    prev = ""
    for i, c in enumerate(word):
        if c.isspace():
            end += style.spacing
            prev = ""
            continue
        level = 0.68 * level + rng.normal(0, 0.058 * variation)
        stem = style.script.get(c) or script.MARKS[c]
        match = None
        if sample:
            match = sample[cursor : cursor + len(stem)]
            cursor += len(stem)
        elif c in style.script:
            # Back off to the most specific available left/right context.
            after = word[i + 1 : i + 2]
            for key in [(prev, c, after), (prev, c, None), (None, c, after)]:
                options = style.contexts.get(key)
                if options:
                    match = options[rng.integers(len(options))]
                    break
        # Keep the original sampling sequence for paired renders at a fixed seed.
        offsets = getattr(style, "offsets", None)
        bounds = None
        if offsets is not None and c in style.script and ("А" <= c <= "я" or c in "ёЁ"):
            stem = offsets.apply(stem, prev, c, word[i + 1 : i + 2])
            bounds = offsets.bounds[c]
            if shifts is not None:
                p = np.vstack(stem)
                e = shifts[i, : len(p)]
                p += np.column_stack(((e[:, 0] + tilt * e[:, 1]) / pace, e[:, 1]))
                stem = np.split(p, np.cumsum(list(map(len, stem)))[:-1])
        elif match:
            original = np.concatenate(stem)
            other = np.concatenate(match)
            other = other - other.mean(0) + original.mean(0)
            mix = original + (0.39 if sample else strength) * np.clip(
                other - original, -0.39, 0.39
            )
            stem = np.split(mix, np.cumsum(list(map(len, stem)))[:-1])
        letter = script.glyph(
            stem,
            rng,
            tilt,
            pace,
            level,
            variation=variation,
            jitter=style.pen_width is None,
        )
        pts = np.concatenate(letter)
        link = bool(
            prev and prev in "абвгдеиклмнопрсчшьыяИ" and c.islower() and c not in "тху"
        )
        gap = rng.uniform(-0.205, -0.085) if link else rng.uniform(0.005, 0.085)
        if prev and c.isalpha() and prev.isalpha():
            gap += advance
        if gaps is not None and prev:
            gap += gaps[i - 1]
        if c in script.MARKS or c.isdigit():
            gap = 0.21
        # Recentring a contextual stroke would remove its learned side bearings.
        origin = pts[:, 0].min()
        width = np.ptp(pts[:, 0])
        bearing = 0.0
        if bounds is not None:
            nominal_left, width = bounds
            bearing = origin - nominal_left
            gap += bearing
        for line in letter:
            line[:, 0] += end + gap - origin
        if link and shifts is not None:
            paths[-1] = bridge(paths[-1], letter[0], local_rng)
        elif link:
            anchor = paths[-1][-1]
            rim = letter[0]
            target = rim[np.argmin(np.linalg.norm(rim - anchor, axis=1))]
            dx, dy = target - anchor
            if -0.48 < anchor[1] < 0.28 and -0.04 < dx < 0.39 and -0.49 < dy < 0.14:
                paths[-1] = np.vstack(
                    [
                        paths[-1],
                        script.smooth(
                            np.stack([anchor, anchor + [0.45 * dx, 0], target])
                        )[1:],
                    ]
                )
        paths.extend(letter)
        end += width + gap - bearing
        prev = c
    if ending:
        tail = script.render(style.script, ending, style.spacing, seed, attempts)
        if tail is None:
            return None
        offset = max(p[:, 0].max() for p in paths) + 0.25
        paths.extend(p + [offset, 0] for p in tail[1])
    width, height, lean, drift, phase = rng.normal(size=5).clip(-1.7, 1.7)
    for p in paths:
        x, y = p.T.copy()
        p[:, 0] = (
            x * (1 + 0.043 * width)
            - 0.083 * lean * variation * y
            + 0.046 * variation * np.sin(2.4 * x + phase)
        )
        p[:, 1] = (
            y * (1 + 0.054 * height)
            + 0.014 * drift * x
            + 0.055 * variation * np.cos(1.7 * x + phase)
        )
    severity = script.evaluate(paths, text)
    if shifts is not None and severity >= 1.0:
        fallback = generate(style, text, seed, attempts, allow_word=False)
        if fallback is not None and fallback[0] < severity:
            return fallback
    return severity, paths, 0
