"""Plan display calculations before drawing. Never cut a rendered stroke."""

import re
import numpy as np

from . import formulas
from .lettering import GRID

_DISPLAY = re.compile(r"\$([^$]+)\$([.,]?)")
_TOKEN = re.compile(
    r"\\(left|right)(?![A-Za-z])\s*(?:\\(?:[A-Za-z]+|.)|.)|\\(?:[A-Za-z]+|.)|[{}()\[\]=]"
)
_ARROWS = (r"\Rightarrow", r"\Leftrightarrow", r"\implies", r"\iff")


def terms(tex):
    """Cut only at outer relations. Unknown layouts stay in MathJax's care."""
    stack = []
    cuts = [0]
    pairs = {"{": "}", "(": ")", "[": "]"}
    for m in _TOKEN.finditer(tex):
        token = m[0]
        if token in (
            r"\begin",
            r"\end",
            r"\over",
            r"\atop",
            r"\choose",
            r"\not",
        ):
            return [tex]
        if m[1] == "left":
            stack.append("right")
        elif m[1] == "right":
            if not stack or stack.pop() != "right":
                return [tex]
        elif token in pairs:
            stack.append(pairs[token])
        elif token in pairs.values():
            if not stack or stack.pop() != token:
                return [tex]
        elif not stack and (token in _ARROWS or token == "="):
            if tex[cuts[-1] : m.start()].strip() and tex[m.end() :].strip():
                cuts.append(m.start())
    if stack:
        return [tex]
    return [tex[a:b] for a, b in zip(cuts, cuts[1:] + [len(tex)])]


def width(boxes):
    from scrawler.formula import X_HEIGHT_EM

    return (max(g["bbox"][2] for g in boxes) - min(g["bbox"][0] for g in boxes)) / (
        1000 * X_HEIGHT_EM
    )


def breaks(parts, widths, target):
    """Take the last safe boundary that fits, even if the tail is short."""
    result = []
    start = 0
    used = 0.0
    for i, size in enumerate(widths):
        # Isolated MathJax terms omit the bearing before a binary relation.
        if i > start and used + 0.85 + size > target:
            result.append("".join(parts[start:i]))
            start, used = i, 0.0
        used += size + (0.85 if i > start else 0)
    result.append("".join(parts[start:]))
    return result


def split_display(line, boxes, target, number):
    match = _DISPLAY.fullmatch(line.strip())
    if not match:
        return [line]
    tex, punctuation = match.groups()
    if width(boxes[formulas.canonical(tex)]) <= target:
        return [line]
    parts = terms(tex)
    if not 2 <= len(parts) <= 128:
        return [line]
    try:
        # Measure complete terms, with fractions, subscripts and exponents intact.
        sizes = formulas.prepare((number, p) for p in parts)
        pieces = breaks(
            parts, [width(sizes[formulas.canonical(p)]) for p in parts], target
        )
        if len(pieces) == 1:
            return [line]
        boxes.update(formulas.prepare((number, p) for p in pieces))
    except ValueError:
        # A macro may need context. The unsplit expression already passed preflight.
        return [line]
    output = [f"${p}$" for p in pieces]
    output[0] = line[: len(line) - len(line.lstrip())] + output[0]
    output[-1] += punctuation
    return output


class Calculations:
    def __init__(self, offsets, model, seed):
        self.offsets = offsets
        self.rng = np.random.default_rng([seed, 1751])
        # Use the actual writing area. The renderer can give back some
        # indentation and reduce the pen height slightly at the right edge.
        self.target = (798 / GRID - model.equation[0]) / (0.91 * model.height[0])
        self.carry = ""
        self.wraps = 0

    def rows(self, rows, boxes, density=lambda: 1.0):
        step = 0
        for i, raw in enumerate(rows):
            self.carry = ""
            display = _DISPLAY.fullmatch(raw.strip())
            if not display:
                step = 0
                yield i, raw, None
                continue
            if not step:
                trend = self.offsets[self.rng.integers(len(self.offsets))]
            target = self.target / max(0.82, density())
            pieces = split_display(raw, boxes, target, i + 1)
            # A carry sign belongs to the ink only. Keep the unmodified
            # substrings for source editing, verification and regeneration.
            repeats = {}
            for j, following in enumerate(pieces[1:]):
                op = _TOKEN.match(following[1:])
                if op and op[0] in ("=", *_ARROWS):
                    repeats[j] = (op[0], pieces[j].strip()[1:-1] + op[0])
            if repeats:
                try:
                    boxes.update(
                        formulas.prepare((i + 1, tex) for _, tex in repeats.values())
                    )
                except ValueError:
                    repeats.clear()
            self.wraps += len(pieces) - 1
            for j, piece in enumerate(pieces):
                # The arrow starts close to the margin again. Only the next
                # complete equation advances the block's indentation.
                offset = (
                    0.0
                    if j or display[1].lstrip().startswith(("=", *_ARROWS))
                    else trend[min(step, len(trend) - 1)]
                )
                self.carry = ""
                if j in repeats:
                    mark, tex = repeats[j]
                    if width(boxes[formulas.canonical(tex)]) <= target * 1.025:
                        self.carry = mark
                yield i, piece, offset
            step += 1
