"""Page index shared by the browser and the Codex skill. All data stays local by default."""

import hashlib
import io
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal
from . import ink, nib


class Problem(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, str_max_length=1200
    )
    topic: str = ""
    problem: str = ""
    method: str = ""
    steps: list[str] = Field(default_factory=list, max_length=12)
    notation: str = ""
    evidence: str = ""
    detail: Literal["short", "normal", "full", "unknown"] = "unknown"
    confidence: Literal["high", "medium", "low"] = "medium"


class Notes(BaseModel):
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, str_max_length=700
    )
    problems: list[Problem] = Field(default_factory=list, max_length=20)
    layout: str = ""
    heading: Literal["none", "homework", "short", "unknown"] = "unknown"
    answer: Literal["label", "bare", "unknown"] = "unknown"
    underline: bool | None = None
    answer_line: bool | None = None


def install(c):
    c.execute(
        "CREATE TABLE IF NOT EXISTS lettering (id TEXT PRIMARY KEY REFERENCES samples(id) ON DELETE CASCADE, shapes TEXT)"
    )
    c.execute("""CREATE TABLE IF NOT EXISTS page_index (
    id TEXT PRIMARY KEY REFERENCES samples(id) ON DELETE CASCADE,
    digest TEXT UNIQUE, filename TEXT, page INTEGER, batch TEXT,
    notes TEXT, origin TEXT)""")
    c.execute(
        "CREATE TABLE IF NOT EXISTS decisions (id TEXT PRIMARY KEY REFERENCES works(id) ON DELETE CASCADE, report TEXT)"
    )


def pages(raw):
    if not raw.startswith(b"%PDF-"):
        yield 1, 1, ink.photo(raw)
        return
    import pypdfium2 as pdfium

    try:
        with pdfium.PdfDocument(raw) as document:
            count = len(document)
            if not 1 <= count <= 60:
                raise ValueError("Разделите документ на части до 60 страниц.")
            for i in range(count):
                page = document[i]
                scale = 1900 / max(page.get_size())
                bitmap = page.render(scale=scale)
                image = bitmap.to_pil().convert("RGB")
                out = io.BytesIO()
                image.save(out, "JPEG", quality=94)
                bitmap.close()
                page.close()
                yield i + 1, count, out.getvalue()
    except pdfium.PdfiumError as e:
        raise ValueError(
            "Не удалось открыть PDF. Проверьте файл и защиту паролем."
        ) from e


def ingest(connect, raw, filename, task="", progress=lambda _: None):
    if len(raw) > 100_000_000:
        raise ValueError("Один файл может занимать до 100 МБ.")
    batch = uuid4().hex
    saved, skipped, failed = [], [], []
    for number, count, source in pages(raw):
        progress(f"Страница {number} из {count} · разбираю строки")
        digest = hashlib.sha256(source).hexdigest()
        with connect() as c:
            duplicate = c.execute(
                "SELECT id FROM page_index WHERE digest=?", (digest,)
            ).fetchone()
        if duplicate:
            skipped.append(duplicate[0])
            continue
        try:
            # For long notebooks, cover all pages, with extra trajectories near the beginning.
            if count > 12 and number > 2:
                refs, layout, crop = ink.trace_page(source, limit=1)
            else:
                refs, layout, crop = ink.trace_page(source)
        except ValueError as exc:
            # A diagram, a continuation or a page of formulas can still be important to the solution.
            thumb = Image.open(io.BytesIO(source)).convert("L")
            thumb.thumbnail((320, 320))
            if np.mean(np.asarray(thumb) < 165) < 0.00015:
                failed.append(f"Стр. {number} — пустой лист.")
                continue
            layout = {"traces": 0, "readings": [], "warning": str(exc)}
            refs = []
            small = io.BytesIO()
            thumb.save(small, "JPEG")
            crop = small.getvalue()
        stream = io.BytesIO()
        np.savez_compressed(stream, *refs)
        key = uuid4().hex
        with connect() as c:
            c.execute(
                "INSERT INTO samples VALUES(?,?,?,?,?,?)",
                (
                    key,
                    task,
                    source,
                    crop,
                    stream.getvalue(),
                    json.dumps(layout, ensure_ascii=False),
                ),
            )
            c.execute(
                "INSERT INTO page_index VALUES(?,?,?,?,?,?,?)",
                (key, digest, Path(filename).name[:180], number, batch, "{}", "local"),
            )
        saved.append(key)
    return dict(saved=saved, skipped=skipped, failed=failed)


def list_pages(c):
    rows = c.execute("""SELECT s.id,s.task,s.layout,p.filename,p.page,p.batch,p.notes,p.origin
    FROM samples s LEFT JOIN page_index p ON s.id=p.id ORDER BY s.rowid""")
    return [
        dict(
            id=r["id"],
            task=r["task"],
            metrics=json.loads(r["layout"]),
            filename=r["filename"] or "Фото",
            page=r["page"] or 1,
            batch=r["batch"] or r["id"],
            notes=json.loads(r["notes"] or "{}"),
            origin=r["origin"] or "legacy",
        )
        for r in rows
    ]


def annotate(c, key, notes: Notes, origin):
    raw = notes.model_dump_json(exclude_defaults=True)
    if len(raw) > 24000:
        raise ValueError("Сократите описание страницы.")
    if not c.execute(
        "UPDATE page_index SET notes=?,origin=? WHERE id=?", (raw, origin, key)
    ).rowcount:
        row = c.execute("SELECT source FROM samples WHERE id=?", (key,)).fetchone()
        if not row:
            raise ValueError("Страница не найдена")
        c.execute(
            "INSERT INTO page_index VALUES(?,?,?,?,?,?,?)",
            (key, hashlib.sha256(row[0]).hexdigest(), "Фото", 1, key, raw, origin),
        )


def source(c, key):
    r = c.execute("SELECT source FROM samples WHERE id=?", (key,)).fetchone()
    if not r:
        raise ValueError("Страница не найдена")
    return r[0]


def references(c, pages, ranked):
    """Cover distinct pages before repeating a page. Prefer lines with readable prose."""
    import re

    priority = {p["id"]: i for i, p in enumerate(ranked)}
    candidates = []
    for page in pages:
        key = page["id"]
        raw = c.execute("SELECT ref FROM samples WHERE id=?", (key,)).fetchone()
        if not raw:
            continue
        values = np.load(io.BytesIO(raw[0]), allow_pickle=False)
        if isinstance(values, np.ndarray):
            candidates.append((0, 0, values, "", key, None))
            continue
        with values:
            for j, text in enumerate(page["metrics"]["readings"]):
                ref = values[f"arr_{j}"]
                alpha = len(re.findall(r"[а-яёА-ЯЁ]", text))
                score = (
                    min(30, alpha)
                    + 14 * alpha / max(1, len(text))
                    - abs(len(ref) - 850) / 160
                )
                score += max(0, 7 - priority.get(key, 10))
                ratios = page["metrics"].get("nib", [])
                candidates.append(
                    (j, score, ref, text, key, ratios[j] if j < len(ratios) else None)
                )
    if not candidates:
        raise ValueError(
            "Не нашлось читаемых штрихов. Добавьте фото одной обычной рукописной строки."
        )
    best = sorted(candidates, key=lambda x: (x[0], -x[1]))
    usable = [t for t in best if t[1] >= 11] or best
    # Legacy profiles retain a crop of the first line. Read at most five of them.
    widths = []
    for j, _, _, _, key, ratio in usable[:5]:
        if ratio is None and j == 0:
            crop = c.execute("SELECT crop FROM samples WHERE id=?", (key,)).fetchone()
            if crop and crop[0]:
                import cv2

                ratio = nib.measure(cv2.imdecode(np.frombuffer(crop[0], np.uint8), 0))
        widths.append(ratio)
    return nib.References(
        [(t[2], t[3]) for t in usable[: max(12, len(pages))]], nib.weight(widths)
    )
