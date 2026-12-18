"""Checked, batched MathJax layout for a single document."""

import copy
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from .ink import MODEL

MATH = MODEL / "tools/mathjax"
ALIAS = re.compile(
    r"\\(arctg|arcctg|tg|ctg|sh|ch|th|cth|cosec|cos|sin|tan)(?![A-Za-z])"
)
REPAIR = "Запустите brc.py repair-math, затем brc.py doctor."


def normalize(text):
    """Accept single-line inline math and standalone display blocks."""

    def display(match):
        inside = (match[2] if match[2] is not None else match[3]).strip()
        return match[1] + "$" + " ".join(inside.splitlines()) + "$"

    text = re.sub(
        r"(?m)^([ \t]*)(?:\\\[([\s\S]*?)\\\]|\$\$([^$]*?)\$\$)[ \t]*$", display, text
    )
    return re.sub(
        r"\\\((.+?)\\\)|\\\[(.+?)\\\]", lambda m: "$" + (m[1] or m[2]) + "$", text
    )


def canonical(tex):
    tex = tex.strip().strip("$").strip()

    def operator(match):
        # Reserve space within the operator, including the fraction's
        # bounding box. Moving the pen alone can collide with superscripts.
        name = r"\,".join(match[1])
        return r"\operatorname{" + name + "}"

    return ALIAS.sub(operator, tex)


def _node():
    bundled = MODEL.parent / "node/bin/node"
    if bundled.is_file():
        return str(bundled)
    path = shutil.which("node")
    if path:
        return path
    for root in ("/opt/homebrew/bin", "/usr/local/bin", os.environ.get("ProgramFiles")):
        if root:
            filename = Path(root) / ("nodejs/node.exe" if os.name == "nt" else "node")
            if filename.is_file():
                return str(filename)
    raise ValueError(
        "Не найден Node.js. Установите Node.js 22.17+ и перезапустите терминал или Codex."
    )


# Extend only the child traversal in the pinned Scrawler SVG reader. Keep
# upstream geometry (including TEXT, radicals and rule boxes) byte-compatible.
# The indices below are SVG paint order, which differs from MathML order.
_WALK = "for(const ch of adaptor.childNodes(node)) walk(ch,M2,out,mm);"
_GROUPS = """
  const type = adaptor.getAttribute(node, 'data-mml-node');
  const roles = {
    msup: ['base','up'], msub: ['base','down'],
    msubsup: ['base','up','down'], munderover: ['base','down','up'],
    munder: ['base','down'], mover: ['base','up']
  }[type];
  const children = adaptor.childNodes(node);
  const start = out.length;
  for (const [i, child] of children.entries()) {
    const first = out.length;
    walk(child,M2,out,mm);
    if (roles && roles.length === children.length) {
      for (let j = first; j < out.length; j++) {
        (out[j].groups ??= []).push([start, type, roles[i]]);
      }
    }
  }
"""


def _layout_command():
    # Only the installed reader is code. User input stays on stdin.
    source = (MATH / "layout.mjs").read_text(encoding="utf-8")
    if source.count(_WALK) != 1:
        return [_node(), "layout.mjs"]
    return [_node(), "--input-type=module", "-e", source.replace(_WALK, _GROUPS)]


def _batch(expressions):
    if not (MATH / "layout.mjs").is_file():
        raise ValueError(
            "Нет layout.mjs. Проверьте установку Scrawler командой brc.py install."
        )
    payload = "".join(
        json.dumps(dict(id=i, tex=t)) + "\n" for i, t in enumerate(expressions)
    )
    try:
        job = subprocess.run(
            _layout_command(),
            input=payload,
            cwd=MATH,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            env=dict(os.environ, LAYOUT_TEXT="1"),
        )
    except subprocess.TimeoutExpired as e:
        raise ValueError(
            "MathJax не ответил за 45 секунд. Разделите длинную формулу."
        ) from e
    except OSError as e:
        raise ValueError(
            f"Не удалось запустить Node.js ({e.strerror}). {REPAIR}"
        ) from e
    if job.returncode:
        reason = (
            "Не установлен mathjax-full"
            if "ERR_MODULE_NOT_FOUND" in job.stderr
            else f"Node.js завершился с кодом {job.returncode}"
        )
        raise ValueError(f"{reason}. {REPAIR}")
    try:
        rows = [json.loads(line) for line in job.stdout.splitlines() if line.strip()]
        valid = len(rows) == len(expressions) and all(
            isinstance(row, dict)
            and row.get("id") == i
            and isinstance(row.get("ok"), bool)
            for i, row in enumerate(rows)
        )
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"MathJax вернул неполный ответ. {REPAIR}")
    return rows


def _expand_integrals(glyphs):
    """Keep MathJax's script positions while sampling each integral separately."""
    for glyph in glyphs:
        count = {"222C": 2, "222D": 3}.get(glyph["c"])
        if not count:
            yield glyph
            continue
        x, y, end, bottom = glyph["bbox"]
        step = (end - x) / count
        for i in range(count):
            yield dict(
                glyph, c="222B", bbox=[x + i * step, y, x + (i + 1) * step, bottom]
            )


def prepare(entries):
    """Map unique TeX expressions to immutable-by-convention source boxes."""
    lines = {}
    for number, expression in entries:
        tex = canonical(expression)
        if not tex:
            raise ValueError(f"Строка {number} · пустая формула.")
        lines.setdefault(tex, number)
    if not lines:
        return {}
    result = {}
    issues = []
    for tex, row in zip(lines, _batch(list(lines))):
        glyphs = row.get("glyphs")
        if not row["ok"] or not glyphs:
            reason = row.get("err") or "нет видимых символов"
        elif any(g["c"] == "5C" for g in glyphs) and r"\backslash" not in tex:
            reason = "неизвестная команда LaTeX"
        else:
            result[tex] = list(_expand_integrals(glyphs))
            continue
        issues.append(f"Строка {lines[tex]} · {tex[:88]} · {reason}")
    if issues:
        raise ValueError("Проверьте формулы.\n" + "\n".join(issues[:6]))
    return result


def probe():
    boxes = prepare([(1, r"\frac{1}{2}"), (2, r"x_i^2+\sqrt{y}"), (3, r"\int x\,dx")])
    if not any(g["c"] == "BAR" for g in boxes[r"\frac{1}{2}"]):
        raise ValueError(f"MathJax потерял черту дроби. {REPAIR}")


class CheckedLayout:
    """Consume checked boxes directly, preserving the original math stroke model."""

    def compose(self, tex, rng):
        from scrawler.formula import LAYOUT_SCALE, _fix_limits

        key = canonical(tex)
        boxes = getattr(self, "boxes", {})
        if key not in boxes:
            boxes.update(prepare([(1, tex)]))
        glyphs = copy.deepcopy(boxes[key])
        placement = getattr(self, "placement", None)
        if placement is None:
            _fix_limits(glyphs)
        else:
            placement.apply(glyphs)
        glyphs, extra = self._own_marks(glyphs, rng)
        paths, missing = self._compose_layout(glyphs, rng)
        paths += extra
        if not paths:
            return None, missing or ["EMPTY"]
        scale = LAYOUT_SCALE * 1000
        return [
            [[p[0] / scale, p[1] / scale] for p in stroke] for stroke in paths
        ], missing

    def _load_base_heights(self, codes):
        # Literal characters used to measure script scale are not TeX commands.
        new = sorted(set(codes) - self._base_heights.keys() - {"BAR", "TEXT"})
        if new:
            for c, row in zip(new, _batch([chr(int(c, 16)) for c in new])):
                bbox = (
                    row["glyphs"][0]["bbox"]
                    if row["ok"] and row.get("glyphs")
                    else None
                )
                self._base_heights[c] = bbox[3] - bbox[1] if bbox else None
