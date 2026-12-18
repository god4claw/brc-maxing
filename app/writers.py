"""Single-machine writer studio. Only this process creates the stored model."""

import base64
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from uuid import uuid4

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from . import archive, ink, nib, styles, transfer


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    page_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    label: str = Field(min_length=3, max_length=44)
    trace: list[tuple[float, float, float]] | None = Field(
        default=None, min_length=80, max_length=1200
    )
    strokes: list[list[tuple[float, float]]] | None = Field(
        default=None, min_length=1, max_length=160
    )
    width: float | None = Field(default=None, ge=0.045, le=0.42)


class Enrollment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=40)
    prompt_only: bool = False
    compare_style: bool = False
    four_pages: bool = False
    lines: list[Line] = Field(min_length=4, max_length=64)


def valid(q):
    if (
        not 80 <= len(q) <= 1200
        or not np.isfinite(q).all()
        or not np.isin(q[:, 2], [0, 1]).all()
    ):
        return False
    if np.max(np.abs(q)) > 60 or q[-1, 2] != 1 or q[0, :2].any():
        return False
    w, h = np.ptp(q[:, :2].cumsum(0), axis=0)
    steps = q[1:, :2][q[:-1, 2] == 0]
    return (
        0.25 < w < 60
        and 0.6 <= h <= 1.01
        and np.linalg.norm(steps, axis=1).max(initial=0) < 0.051
        and transfer.features(q) is not None
    )


def tablet_trace(strokes):
    from make_ref import to_ref

    if sum(map(len, strokes)) > 16000 or not all(strokes):
        raise ValueError("Разделите запись на более короткие строки.")
    points = np.concatenate(strokes)
    h = np.ptp(points[:, 1])
    if not np.isfinite(points).all() or np.abs(points).max() > 4096 or h < 4:
        raise ValueError("Напишите слово крупнее.")
    travel = sum(
        np.linalg.norm(np.diff(stroke, axis=0), axis=1).sum() for stroke in strokes
    )
    if travel > 60 * h:
        raise ValueError("Слишком длинная строка. Запишите несколько слов отдельно.")
    return to_ref(strokes)


def vector_sample(raw):
    from training.vector_ink import read_svg

    strokes = read_svg(raw)
    q = tablet_trace(strokes)
    if not valid(q):
        raise ValueError("Нужна одна короткая фраза с разборчивыми штрихами.")
    return dict(strokes=strokes, label=ink.pen_model().read(q))


def scan(raw):
    if len(raw) > 16_000_000:
        raise ValueError("Выберите файл до 16 МБ.")
    rows = []
    for page, count, source in archive.pages(raw):
        try:
            crops, _ = ink.scan(source, training_crops=True)
        except ValueError:
            continue
        page_id = hashlib.sha256(source).hexdigest()
        remaining = min(12, max(2, (64 - len(rows) + count - page) // (count - page + 1)))
        for crop in crops[:12]:
            try:
                q = ink.trace_crop(crop)
            except (ValueError, SystemExit):
                continue
            if not valid(q):
                continue
            rows.append(
                dict(
                    image=base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode(),
                    page=page,
                    page_id=page_id,
                    label=ink.pen_model().read(q),
                    trace=q.tolist(),
                    width=nib.measure(crop),
                )
            )
            remaining -= 1
            if len(rows) == 64:
                return rows
            if not remaining:
                break
    if not rows:
        raise ValueError(
            "Не нашёл подходящих строк. Попробуйте крупный снимок нескольких слов."
        )
    return rows


def prepare(lines):
    tablet = lines[0].strokes is not None
    rows, seen, labels = [], set(), set()
    for i, line in enumerate(lines, 1):
        if (
            (line.strokes is not None) != tablet
            or (line.trace is not None) == tablet
            or (tablet and line.width is not None)
        ):
            raise ValueError("Используйте один источник для всего профиля.")
        word = " ".join(line.label.split())
        if (
            not re.fullmatch(r"[а-яА-ЯёЁ .,!?\-]+", word)
            or len(transfer.letters(word)) < 3
        ):
            raise ValueError(
                f"Строка {i}. Оставьте короткую русскую фразу без формул и цифр."
            )
        q = tablet_trace(line.strokes) if tablet else np.asarray(line.trace)
        if not valid(q):
            raise ValueError(
                f"Строка {i}. Запишите от одного до трёх слов обычным почерком."
            )
        q = q.astype("float32")
        key = q.round(5).tobytes()
        if word.casefold() in labels or key in seen:
            raise ValueError(f"Повтор в строке {i}. Нужны разные фразы и записи.")
        labels.add(word.casefold())
        seen.add(key)
        rows.append((q, word, line.width))
    split = 6 if len(rows) >= 32 else 4 if len(rows) >= 16 else 2 if len(rows) >= 7 else 1
    return rows[:-split], rows[-split:], tablet


def build(connect, payload, progress):
    from training import fit_lora

    if payload.prompt_only and payload.compare_style:
        raise ValueError("Выберите один режим создания профиля.")
    frozen = payload.prompt_only or payload.compare_style
    name = payload.name.strip()
    if not name or name.casefold() in styles.MODELS:
        raise ValueError("Выберите другое имя профиля.")
    with connect() as db:
        if db.execute("SELECT 1 FROM writers WHERE name=?", (name,)).fetchone():
            raise ValueError("Профиль с таким именем уже есть.")
    progress("Проверяю записи")
    cost = fit_lora.ProfileCost()
    fit, dev, tablet = prepare(payload.lines)
    page_ids = {line.page_id for line in payload.lines[:len(fit)] if line.page_id}
    if payload.four_pages and (tablet or len(page_ids) < 4):
        raise ValueError("Для настройки нужны проверенные фразы с четырёх разных страниц.")
    fit_lora.validate(dev, ink.pen_model(), minimum=1)
    cost.finish("prepare")
    progress("Настраиваю почерк на этом компьютере")
    state = (
        fit_lora.prompt(fit, tablet=tablet) if frozen
        else fit_lora.train(fit, steps=max(24, len(fit)), tablet=tablet)
    )
    cost.finish("fit")
    progress("Проверяю почерк на отложенном тексте")
    previews = {}
    with tempfile.TemporaryDirectory() as tmp:
        if frozen:
            path, report = fit_lora.preview_prompt(
                state, dev, Path(tmp), tablet=tablet, preview=previews,
                compare=payload.compare_style,
            )
        else:
            path, report = fit_lora.select_profile(
                state, dev, Path(tmp), preview=previews, compare_scan=tablet,
                progress=progress,
            )
        variants = {p.stem if p.stem != "candidate" else "lora": p for p in previews}
        samples = {k: [q.tolist() for q in previews[p]] for k, p in variants.items()}
        models = {k: p.read_bytes() for k, p in variants.items()}
        winner = next(k for k, p in variants.items() if p == path)
    cost.finish("selection")
    key = "writer-" + uuid4().hex
    meta = dict(
        source="tablet" if tablet else "scan",
        fit=len(fit),
        fit_pages=len(page_ids) if not tablet else None,
        cost=cost.data,
        profile_bytes=len(models[winner]),
        **report,
        recommended=winner,
    )
    try:
        with connect() as db:
            db.execute(
                "INSERT INTO writers(id,name,model,info) VALUES(?,?,?,?)",
                (key, name, models[winner], json.dumps(meta)),
            )
            db.executemany(
                "INSERT INTO writer_options VALUES(?,?,?)",
                [(key, k, v) for k, v in models.items() if k != winner],
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Профиль с таким именем уже есть.") from exc
    return dict(id=key, samples=samples, **meta)


def choose(db, key, variant):
    """Confirm a preview once. Neither names nor filenames are interpreted as paths."""
    db.execute("BEGIN IMMEDIATE")
    row = db.execute("SELECT model,info FROM writers WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Профиль больше не доступен.")
    data, meta = row[0], json.loads(row[1])
    if meta.get("confirmed") == variant:
        return {"ok": True}
    if meta.get("confirmed") or "recommended" not in meta:
        raise ValueError("Выбор уже сохранён.")
    if variant != meta["recommended"]:
        other = db.execute(
            "SELECT model FROM writer_options WHERE writer=? AND variant=?",
            (key, variant),
        ).fetchone()
        if not other:
            raise ValueError("Такого варианта нет.")
        data = other[0]
    meta.update(
        confirmed=variant,
        profile_bytes=len(data),
        selected=variant if variant in ("lora", "contrast") else "prompt",
        domain="scan" if variant == "scan" else meta["source"],
    )
    db.execute(
        "UPDATE writers SET model=?, info=? WHERE id=?", (data, json.dumps(meta), key)
    )
    db.execute("DELETE FROM writer_options WHERE writer=?", (key,))
    return {"ok": True}


def listing(db):
    return [
        dict(id=k, name=n, **json.loads(meta))
        for k, n, meta in db.execute(
            "SELECT id,name,info FROM writers ORDER BY rowid DESC"
        )
    ]


def exists(db, key):
    return (
        re.fullmatch("writer-[a-f0-9]{32}", key)
        and db.execute("SELECT 1 FROM writers WHERE id=?", (key,)).fetchone()
        is not None
    )


def load(db, key):
    row = db.execute("SELECT model,info FROM writers WHERE id=?", (key,)).fetchone()
    if not row:
        raise ValueError("Личный профиль удалён. Выберите другой почерк.")
    neural = styles.Style(io.BytesIO(row[0]), key)
    # Only an explicitly paired local writer may reuse a curated alphabet.
    # A missing optional alphabet falls back to the stored neural profile.
    pair = json.loads(row[1]).get("alphabet")
    if not pair or pair["style"] not in styles.MODELS:
        return neural
    weights = np.asarray(pair["width"], dtype=float)
    if weights.shape != (6,) or not np.isfinite(weights).all():
        raise ValueError("Повреждены пропорции почерка.")
    hand = styles.load(pair["style"])
    hand.width_fit = weights
    hand.neural_fallback = neural
    return hand
