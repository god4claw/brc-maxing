"""Flow prose on squared paper using measured ink widths, in x-heights."""

from dataclasses import dataclass
import re

import numpy as np

from .lettering import GRID


def continues(raw, following):
    """Treat manual breaks in long prose as soft. Keep display work separate."""
    line = raw.strip()
    if (
        len(line) < 32
        or line.endswith((":", ";"))
        or not following.strip()
        or raw.startswith("  ")
        or following.startswith("  ")
    ):
        return False
    if any(re.fullmatch(r"\$[^$]+\$[.,]?", s.strip()) for s in (raw, following)):
        return False
    if re.match(
        r"(?:[-•№—]|\d+[.)]|[а-яa-z]\)|Задача\b|Ответ\b|Решение\b)",
        following.strip(),
        re.I,
    ):
        return False
    return (
        len(following.strip()) >= 28
        or following.strip()[0].islower()
        or following.strip().startswith("$")
    )


@dataclass
class Word:
    paths: list
    width: float
    gap: float
    source: int
    text: str


class GridFlow:
    def __init__(self, hand, seed):
        self.hand = hand
        self.rng = np.random.default_rng([seed, 913])
        self.pending = []
        self.width = 0
        self.previous = None
        self.lift = 0

    def blank(self):
        return GRID * self.rng.uniform(1.45, 2.15)

    def push(self, paths, bounds, math, word, source, raw, position):
        # Keep the original spelling (including TeX delimiters and dashes)
        # with the ink, so proofing still works after a wrap.
        tail = raw.lstrip()
        n = len(word) + (2 if math and tail.startswith("$") else 0)
        attached = not math and bool(re.match(r"^-[а-яёА-ЯЁ]", word))
        glued = word[0] in ".,:;!?" or attached
        gap = 0.0
        model = self.hand.model
        if self.pending:
            if glued:
                gap = 0.19
            else:
                gap = self.hand.gap(self.previous, (math, word), position)
                cells = gap * model.height[0] + self.rng.normal(0, 0.32)
                gap = np.clip(cells, 0.77, 3.05) / model.height[0]
        if not self.pending:
            self.edge = self.rng.uniform(1.015, 1.103)

        width = np.ptp(bounds[:, 0])
        # Tilt about the centre. Do not bend fractions, indices or pen joins.
        if not glued:
            self.lift = np.clip(
                0.44 * self.lift + self.rng.normal(0, 0.14), -0.29, 0.29
            )
        slope = 0 if math else np.clip(self.rng.normal(0, 0.029), -0.06, 0.06)
        slope = np.clip(slope, -0.44 / max(width, 1), 0.44 / max(width, 1))
        transform = np.array([[1.0, slope], [0.0, 1.0]])
        origin = [bounds[:, 0].min(), 0]
        shift = [0, self.lift - slope * width / 2]
        paths = [(p - origin) @ transform + shift for p in paths]
        if not glued or self.previous is None:
            self.previous = (math, word)
        self.pending.append(
            Word(paths, width, gap, source, raw[: len(raw) - len(tail) + n])
        )
        self.width += width + gap
        return tail[n:]

    def ready(self, factor):
        model = self.hand.model
        target = (798 / GRID - model.margin[0]) / (model.height[0] * factor)
        # Dense sheets would otherwise lose width when fit_sheet scales
        # the ink down at the end. Use part of that budget before wrapping.
        target *= 1 + 0.62 * (1 - factor)
        return (
            len(self.pending) > 1
            and self.pending[-1].gap > 0.19
            and self.width > target * self.edge
            and not (
                self.pending[-1].text.strip() == "ч.т.д." and self.width < 1.27 * target
            )
        )

    def take(self, wrap=False):
        stop = len(self.pending) - int(wrap)
        if wrap:
            # Carry short prepositions and a dash with the following word.
            while stop > 1 and self.pending[stop - 1].text.strip().lower() in {
                "в",
                "к",
                "у",
                "с",
                "и",
                "на",
                "из",
                "по",
                "от",
                "до",
                "о",
                "—",
                "для",
                "над",
                "при",
            }:
                stop -= 1
        row, self.pending = self.pending[:stop], self.pending[stop:]
        self.width = 0
        if self.pending:
            self.pending[0].gap = 0
            self.width = sum(w.width + w.gap for w in self.pending)
            self.edge = self.rng.uniform(1.015, 1.103)
        else:
            self.previous = None
            self.lift = 0
        parts, sources, text = [], [], ""
        spaces = []
        x = 0
        for w in row:
            if not sources or w.source != sources[-1]:
                if sources:
                    text += " "
                sources.append(w.source)
            text += w.text
            if w.gap > 0.19:
                spaces.append((len(parts), w.gap))
            x += w.gap
            parts.extend(p + [x, 0] for p in w.paths)
            x += w.width
        return parts, dict(lines=sources, text=text.strip(), spaces=spaces)
