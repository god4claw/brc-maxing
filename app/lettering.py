"""Local outline library. Keep word masks tied to the source samples."""

import re
import random
import json
from functools import lru_cache
import cv2
import numpy as np

W, H = 827, 1070
GRID = 19.15


def outlines(mask, scale, baseline):
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        if cv2.contourArea(contour) < scale * scale * 0.075:
            continue
        p = cv2.approxPolyDP(contour, scale * 0.14, True).reshape(-1, 2)
        if len(p) >= 3:
            paths.append(p / scale - [0, baseline])
    if not paths:
        raise ValueError("В рамке не найдено чернил")
    left = min(p[:, 0].min() for p in paths)
    return [np.round(p - [left, 0], 2).tolist() for p in paths]


def calibrate(c, source, boxes):
    """boxes: page -> [[token, left, top, right, bottom, baseline], ...] at 1070 height."""
    from .archive import pages
    import pypdfium2 as pdfium
    import hashlib

    if (
        not isinstance(boxes, dict)
        or not boxes
        or any(
            not isinstance(regions, list) or not regions for regions in boxes.values()
        )
    ):
        raise ValueError("Нужны номера страниц и списки рамок.")
    if not source.startswith(b"%PDF-"):
        raise ValueError("Нужен исходный PDF")
    ids = {}
    for n, _, data in pages(source):
        if str(n) in boxes:
            row = c.execute(
                "SELECT id FROM page_index WHERE digest=?",
                (hashlib.sha256(data).hexdigest(),),
            ).fetchone()
            if not row:
                raise ValueError(f"Страница {n} отсутствует в архиве")
            ids[n] = row[0]
    if len(ids) != len(boxes):
        raise ValueError("Проверьте номера страниц в разметке")
    count = 0
    with pdfium.PdfDocument(source) as doc:
        for n, key in ids.items():
            page = doc[n - 1]
            scale = 5
            if page.get_width() / page.get_height() > 2:
                raise ValueError("Для разметки используйте вертикальный лист.")
            bitmap = page.render(scale=scale * H / page.get_height(), grayscale=True)
            data = bitmap.to_numpy().reshape(bitmap.height, bitmap.width)
            bank = {}
            for box in boxes[str(n)]:
                if (
                    not isinstance(box, list)
                    or len(box) != 6
                    or not isinstance(box[0], str)
                    or not all(isinstance(v, (int, float)) for v in box[1:])
                ):
                    raise ValueError(
                        "Укажите слово, четыре координаты и базовую линию."
                    )
                name, left, top, right, bottom, base = box
                if not name or not (
                    0 <= left < right <= data.shape[1] / scale
                    and 0 <= top < bottom <= H
                    and top <= base <= bottom
                ):
                    raise ValueError(f"Проверьте рамку {name}")
                mask = (
                    data[
                        round(top * scale) : round(bottom * scale),
                        round(left * scale) : round(right * scale),
                    ]
                    < 125
                ).astype(np.uint8)
                try:
                    paths = outlines(mask, scale, base - top)
                except ValueError as e:
                    raise ValueError(f"{name} · {e}") from e
                bank.setdefault(name, []).append(paths)
                count += 1
            bitmap.close()
            page.close()
            c.execute(
                "INSERT OR REPLACE INTO lettering VALUES(?,?)",
                (key, json.dumps(bank, separators=(",", ":"))),
            )
    return count


def bank(c):
    result = {}
    for row in c.execute("SELECT shapes FROM lettering ORDER BY rowid"):
        for name, variants in json.loads(row[0]).items():
            result.setdefault(name, []).extend(variants)
    return result


# Pen skeletons for out-of-vocabulary words. Normalized to a 10 unit x-height.
STROKES = {
    "а": "9,8 6,11 1,8 0,1 3,0 8,6 9,10 8,1 10,0 12,3",
    "б": "9,22 8,19 1,16 0,1 4,0 10,5 9,11 5,10 1,6 2,1 7,1 11,3",
    "в": "0,0 0,12 2,20 7,24 8,18 3,12 0,9 6,11 10,7 6,1 1,0 0,3 3,2 10,3",
    "г": "0,7 4,11 9,10 7,6 2,3 4,-1 10,1 12,3",
    "д": "9,8 6,11 0,7 0,0 4,1 9,10 8,-9 3,-13 0,-10 6,-4 12,3",
    "е": "0,4 5,6 9,10 5,11 1,8 1,2 4,0 10,2 12,4",
    "ж": "0,10 6,5 0,0|7,10 6,0|14,10 7,5 13,0 16,3",
    "з": "0,8 4,11 9,9 7,6 3,5 9,4 8,-3 4,-11 0,-9 2,-6 12,3",
    "и": "0,10 0,1 2,0 6,4 9,11 8,0 10,0 13,3",
    "к": "1,10 0,0|0,5 4,6 8,11|3,6 8,0 12,2",
    "л": "0,2 2,0 5,6 6,12 9,1 12,0 14,3",
    "м": "0,2 2,0 5,11 8,0 13,11 13,0 15,0 17,3",
    "н": "0,10 0,0|1,4 10,6|10,10 9,1 12,1 13,3",
    "о": "8,9 4,11 0,7 0,1 5,0 9,4 9,10 6,10 8,6 12,6",
    "п": "1,10 0,0 3,8 8,11 9,7 8,0 11,1 13,3",
    "р": "0,8 1,10 1,-12 1,6 5,10 10,9 9,3 4,0 2,2 10,2 12,3",
    "с": "8,7 9,11 3,10 0,5 1,0 7,1 11,4",
    "т": "0,10 0,0 3,8 6,11 6,0 9,9 13,11 13,0 16,1 17,3",
    "у": "0,10 0,2 3,0 9,10 8,-7 5,-12 1,-11 1,-7 13,3",
    "ф": "7,8 3,11 0,7 0,0 5,1 8,10 8,19 7,-11 8,7 13,11 16,6 13,0 9,1 14,2 17,4",
    "х": "1,10 8,0 11,2|9,10 0,0",
    "ц": "0,10 0,0 4,1 9,11 9,0 13,1 12,-7 11,-4 15,3",
    "ч": "0,10 0,5 2,3 9,6|10,10 9,0 12,2",
    "ш": "0,10 0,0 4,1 7,11 7,0 11,1 15,10 15,0 18,2",
    "ь": "0,10 0,0 7,1 9,5 5,7 0,5 1,1 7,1 12,3",
    "ы": "0,10 0,0 7,1 9,5 6,7 0,4|13,10 12,0 16,2",
    "э": "0,9 4,11 9,9 9,3 5,0 0,1|3,5 9,6",
    "ю": "0,10 0,0|0,5 6,6 11,11 15,9 14,3 10,0 6,1 6,8 10,11 14,8 18,6",
    "я": "9,9 5,11 1,9 2,5 8,5 4,5 1,0 0,1|9,10 9,0 12,3",
    "0": "7,17 2,14 0,6 1,0 6,0 10,7 10,15 6,17",
    "1": "0,11 7,17 6,0|1,0 11,1",
    "2": "0,12 3,17 10,18 12,13 8,7 0,0 6,2 13,1",
    "3": "0,15 6,18 13,17 9,12 3,9 11,10 13,5 6,0 0,1",
    "4": "9,18 0,6 14,7|11,13 10,0",
    "5": "12,17 2,17 1,9 7,11 11,8 9,2 2,0 0,2",
    "6": "10,17 5,16 0,8 1,1 7,0 11,6 8,10 3,9 1,5",
    "7": "0,16 13,17 4,0|4,8 12,9",
    "8": "3,11 0,15 4,18 11,16 7,11 0,6 1,0 8,0 12,6 3,11",
    "9": "10,14 7,18 0,14 0,8 6,8 10,16 9,5 6,0 1,0",
    "·": "0,6 0,7",
    "±": "0,8 12,8|6,14 6,3|0,0 12,0",
    "F": "0,0 1,17 14,18|0,9 10,10",
    "V": "0,18 5,-1 15,18",
    "T": "0,17 15,18|8,17 7,0",
    "K": "0,17 0,0|14,18 0,7 13,0",
    "P": "1,0 0,17 8,19 14,16 12,10 4,8 1,9",
    "C": "14,14 13,19 6,17 0,9 1,1 7,0 14,4",
    "∏": "1,0 1,19 15,19 15,0",
    "∑": "15,18 0,18 10,9 0,0 16,0",
    "∅": "7,16 1,13 0,4 4,0 12,2 14,10 11,16 6,16|0,-2 14,19",
    "∩": "0,0 1,11 6,15 11,12 13,0",
    "∈": "11,13 1,13 0,1 9,1|0,7 8,7",
    "∀": "0,16 7,0 14,17|3,10 11,10",
    "(": "7,20 0,12 0,3 6,-5",
    ")": "0,20 6,12 6,4 0,-5",
    "{": "8,19 3,18 4,9 0,7 4,6 3,-2 8,-4",
    "}": "0,19 5,18 4,9 8,7 4,6 5,-2 0,-4",
    "|": "0,17 0,-2",
    "/": "0,-2 9,18",
    "=": "0,9 13,9.5|0,4 13,4.4",
    "+": "0,6 12,6|6,12 6,1",
    "−": "0,6 12,6",
    "-": "0,5 7,6",
    "—": "0,6 19,6",
    ">": "0,13 11,6 0,0",
    "<": "11,13 0,6 11,0",
    "⇒": "0,9 14,9|0,4 14,4|9,14 18,6 9,-1",
    ".": "0,1 0,0",
    ",": "1,1 0,-4",
    ":": "0,9 0,8|0,1 0,0",
    "№": "0,0 5,13 8,0 17,14|19,10 22,14 26,13 23,9 19,10|18,6 24,6",
    "d": "9,9 5,11 0,6 0,0 6,2 10,18 9,1 12,1",
    "g": "9,9 5,11 0,7 0,0 6,1 10,11 9,-7 4,-10 0,-8",
    "i": "1,10 0,0 3,1|1,16 1,15",
    "j": "6,10 5,-7 1,-9 0,-7|6,15 6,16",
    "r": "0,10 0,0 1,6 5,11 9,9",
    "s": "9,9 6,11 1,9 2,6 8,4 7,0 1,0 0,1",
    "t": "4,15 3,1 6,0 9,2|0,10 9,11",
    "v": "0,10 4,0 10,11",
    "m": "0,10 0,0 3,9 7,10 7,0 10,9 14,10 15,0",
    "l": "0,0 8,18 8,12 1,4 2,0 9,1",
    "А": "0,0 9,19 14,0|2,7 13,8",
    "В": "0,0 1,17 6,20 12,17 10,11 2,8 11,10 15,5 11,0 2,0 0,3",
    "П": "1,0 0,18 15,18 14,1 17,0",
    "С": "14,14 13,19 6,17 0,9 1,1 7,0 14,4",
    "Т": "0,17 15,18|8,17 7,0",
    "К": "0,17 0,0|14,18 0,7 13,0",
    "Е": "12,14 13,18 4,18 1,12 8,9 0,7 0,1 8,0 14,3",
    "И": "0,17 0,0 5,2 14,18 14,1 17,1",
    "Н": "0,18 0,0|0,8 14,10|14,18 14,0",
}
STROKES.update(
    {
        "й": STROKES["и"] + "|3,16 5,13 10,16",
        "ё": STROKES["е"] + "|1,15 1,14|7,15 7,14",
        "щ": STROKES["ш"] + "|18,2 17,-6 21,3",
        "ъ": "0,10 4,10 4,0 12,1 13,6 5,5",
        "≠": STROKES["="] + "|2,-1 11,14",
        "≥": STROKES[">"] + "|0,-3 11,-3",
        "≤": STROKES["<"] + "|0,-3 11,-3",
    }
)
for a, b in zip("xeankop×A", "хеапкорхА"):
    STROKES[a] = STROKES[b]


@lru_cache(maxsize=256)
def skeleton(letter):
    raw = STROKES.get(letter, STROKES.get(letter.lower()))
    if not raw:
        raise ValueError(
            f"Нет образца для знака «{letter}». Дополните словарь или выберите нейросеть."
        )
    mask = np.zeros((240, 270), np.uint8)
    slant = 0.13 if letter.isalpha() else 0.025
    for segment in raw.split("|"):
        arr = np.array([list(map(float, p.split(","))) for p in segment.split()])
        if letter not in STROKES:
            arr *= 1.35
        if letter.isalpha() and letter.islower() or letter in "(){}03689СC":
            for _ in range(2):
                arr = np.vstack(
                    [
                        arr[0],
                        np.stack(
                            [
                                0.75 * arr[:-1] + 0.25 * arr[1:],
                                0.25 * arr[:-1] + 0.75 * arr[1:],
                            ],
                            axis=1,
                        ).reshape(-1, 2),
                        arr[-1],
                    ]
                )
        arr[:, 0] += slant * arr[:, 1]
        cv2.polylines(
            mask, [np.int32(np.round((arr * [1, -1] + [6, 26]) * 6))], False, 1, 9
        )
    return outlines(mask, 6, 26)


def group(text, pos):
    if pos >= len(text):
        raise ValueError("Не указан индекс")
    if text[pos] != "{":
        return text[pos], pos + 1
    depth = 1
    for j in range(pos + 1, len(text)):
        depth += (text[j] == "{") - (text[j] == "}")
        if not depth:
            if j == pos + 1:
                raise ValueError("Пустой индекс")
            return text[pos + 1 : j], j + 1
    raise ValueError("Не закрыта группа индекса")


def shift(paths, x, y=0, sx=1, sy=1):
    return [p * [sx, sy] + [x, y] for p in paths]


STROKES.update(
    {
        "ℓ": "0,3 5,7 11,17 11,21 7,19 3,10 3,1 7,0 12,4",
        "D": "1,17 2,0|0,17 8,19 15,14 14,5 8,1 0,0",
        "b": "0,18 0,0 2,7 7,10 10,6 6,1 1,1",
        "c": STROKES["с"],
        "y": STROKES["у"],
        "f": STROKES["ф"],
        "√": "0,7 3,8 6,0 12,20 18,20",
        "∞": "9,6 4,12 0,9 0,3 4,2 14,11 18,9 18,3 14,2 9,6",
        "R": "0,0 1,17 11,18 14,14 11,9 2,8 14,0",
        "G": "14,15 11,19 4,15 1,9 1,1 8,0 13,6 7,7",
        "ℝ": "0,0 1,17 11,18 14,14 11,9 2,8 14,0|4,16 4,0",
        "∫": "0,-5 3,-7 7,-5 8,19 11,22 14,21",
        "π": "1,9 14,11|5,9 3,0|11,10 11,1 14,1",
        "∂": "1,17 6,18 11,12 9,3 4,0 0,2 1,8 5,10 10,8",
        "Δ": "0,0 8,18 15,0 0,0",
        "→": "0,6 18,6|11,12 18,6 12,0",
        "∣": STROKES["|"],
        "²": "0,16 5,20 8,17 0,10 8,10",
        "³": "0,18 7,18 3,14 8,14 6,10 0,10",
        "!": "1,17 0,5|0,1 0,0",
        "?": "0,13 5,18 11,15 9,10 5,8 5,5|5,1 5,0",
    }
)


def normalize(text):
    text = re.sub(r"\\(?:left|right)(?=[()])", "", text)
    text = re.sub(r"\\(?:quad|qquad)\b", " ", text)
    text = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", text)
    for _ in range(3):
        text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    text = text.replace("²", "^2").replace("³", "^3")
    for key, value in [
        (r"\cdot", "·"),
        (r"\pi", "π"),
        (r"\int", "∫"),
        (r"\infty", "∞"),
        (r"\to", "→"),
        (r"\times", "×"),
        (r"\pm", "±"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\neq", "≠"),
        (r"\Rightarrow", "⇒"),
        (r"\in", "∈"),
        (r"\sum", "∑"),
        (r"\prod", "∏"),
    ]:
        text = re.sub(re.escape(key) + r"(?![a-zA-Z])", value, text)
    return text.replace("$", "")


def tokens(s):
    start = 0
    i = 0
    while i < len(s):
        if s[i] in "^_":
            if start == i or i + 1 == len(s) or s[i + 1].isspace():
                raise ValueError("Проверьте основание и индекс.")
            _, i = group(s, i + 1)
        elif s[i].isspace():
            if start < i:
                yield s[start:i]
            i += 1
            start = i
        else:
            i += 1
    if start < len(s):
        yield s[start:]


def generate(text, library, seed=0):
    if not library:
        raise ValueError("Сначала разметьте слова из архива.")
    if not text.strip() or len(text) > 5000:
        raise ValueError("Укажите текст до 5000 знаков.")
    rng = random.Random(seed)
    used = drawn = 0

    def shape(name):
        nonlocal used, drawn
        if name in library:
            raw = rng.choice(library[name])
            used += 1
        else:
            raw = skeleton(name)
            drawn += 1
        sy = rng.uniform(0.94, 1.05)
        sx = rng.uniform(0.94, 1.06)
        if name not in library and "а" <= name <= "я":
            sy *= 0.93
        dy = rng.uniform(-0.75, 0.65)
        tilt = rng.uniform(-0.085, 0.085)
        paths = [np.array(p) @ np.array([[sx, 0], [tilt, sy]]) + [0, dy] for p in raw]
        return paths, max(p[:, 0].max() for p in paths)

    def word(s, depth=0):
        if depth > 3:
            raise ValueError("Слишком много уровней индексов.")
        x = 0
        paths = []
        i = 0
        while i < len(s):
            ch = s[i]
            if ch in "^_":
                scripts = {}
                while i < len(s) and s[i] in "^_" and s[i] not in scripts:
                    key = s[i]
                    arg, i = group(s, i + 1)
                    scripts[key] = word(arg, depth + 1)
                widths = []
                for key, (a, w) in scripts.items():
                    paths += shift(a, x, 7 if key == "_" else -11, 0.67, 0.67)
                    widths.append(w * 0.67)
                x += max(widths) + 1
                continue
            if ch == " ":
                i += 1
                x += 6
                continue
            name = ch
            if s[i:] in library:
                name = s[i:]
            elif ch.isalpha():
                j = i + 1
                while j < len(s) and s[j].isalpha():
                    j += 1
                if s[i:j] in library:
                    name = s[i:j]
                elif "а" <= ch <= "я":
                    for end in range(min(i + 14, j), i + 3, -1):
                        if s[i:end] in library:
                            name = s[i:end]
                            break

            if name in ("∏", "∑") and i + 1 < len(s) and s[i + 1] in "^_":
                a, w = shape(name)
                i += 1
                labels = []
                while i < len(s) and s[i] in "^_" and len(labels) < 2:
                    key = s[i]
                    arg, i = group(s, i + 1)
                    labels.append((key, *word(arg, depth + 1)))
                size = max(w, *[b * 0.56 for _, _, b in labels])
                paths += shift(a, x + (size - w) / 2, 2)
                for key, b, bw in labels:
                    paths += shift(
                        b,
                        x + (size - bw * 0.56) / 2,
                        11 if key == "_" else -18,
                        0.56,
                        0.56,
                    )
                x += size + 3
                continue
            piece, width = shape(name)
            if ch in "=+≥≤≠⇒−<>∈∩":
                x += 2
            paths += shift(piece, x)
            i += len(name)
            joined = "А" <= name[0] <= "я" and i < len(s) and "а" <= s[i] <= "я"
            x += width + (-2.25 if joined else (3.2 if ch in "=+≥≤≠⇒−<>∈∩" else 1.45))
        return paths, x

    pages = []
    page = []
    line = 0

    def put(items, center, indented):
        nonlocal page, line
        if line >= 27 or center and line >= 25:
            pages.append(page)
            line = 0
            page = []
        y = (3 if not pages else 2) * GRID - 2 + line * GRID * 2
        if y > 1054:
            pages.append(page)
            line = 0
            page = []
            y = 2 * GRID - 2
        left = rng.uniform(25, 47) + (rng.uniform(25, 65) if indented else 0)
        width = sum(w for _, w in items)
        spaces = max(0, len(items) - 1)
        available = 805 - left
        gap = min(rng.uniform(18, 26), max(9, (available - width) / max(1, spaces)))
        total = width + gap * spaces
        if center:
            left = max(25, (W - total) * 0.5 + rng.uniform(-28, 12))
        scale = min(1, (805 - left) / total)
        x = left
        for parts, w in items:
            for p in shift(parts, x, y + rng.uniform(-1.35, 1.25), scale, 1):
                if (
                    p[:, 1].min() < 0
                    or p[:, 1].max() > H
                    or p[:, 0].min() < 0
                    or p[:, 0].max() > W
                ):
                    raise ValueError("Строка вышла за границы листа.")
                page.append(p.round(2).tolist())
            x += (gap + w) * scale
        line += 1

    for raw in text.splitlines():
        stripped = raw.strip()
        if stripped == "---":
            if page:
                pages.append(page)
            line = 0
            page = []
            continue
        if not stripped:
            if page:
                line += 1
            continue
        center = bool(re.fullmatch(r"(?:Задача\s*)?№\s*\d+\.?", stripped))
        items = []
        for token in tokens(stripped):
            item = word(token)
            if item[1] > 1040:
                raise ValueError("Разбейте длинную формулу пробелами.")
            if items and sum(w + 9 for _, w in items) + item[1] > 970:
                put(items, False, False)
                items = []
            items.append(item)
        if not items:
            raise ValueError("Проверьте индексы.")
        put(items, center, raw.startswith("  "))
    if page:
        pages.append(page)
    if not pages or len(pages) > 8:
        raise ValueError("Нужно от 1 до 8 листов.")
    return pages, dict(format="outlines", sampled=used, synthesized=drawn)
