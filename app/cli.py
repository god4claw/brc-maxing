"""Local CLI. Codex supplies problem analysis and solved text directly, without a second LLM."""

import argparse
import json
import sys
import secrets
from pathlib import Path
from . import archive, profile, ink, solver, lettering, pen, styles, formulas, writers
from .main import db, save_work
from uuid import uuid4
from .document import pdf, INKS


def log(text):
    print(text, file=sys.stderr, flush=True)


def review(source, folder, page=None):
    """Render the exported PDF itself for visual inspection by the skill."""
    from contextlib import closing
    import pypdfium2 as pdfium

    files = []
    with pdfium.PdfDocument(str(source)) as doc:
        if page is not None and not 1 <= page <= len(doc):
            raise ValueError(f"В PDF страниц — {len(doc)}.")
        folder.mkdir(parents=True, exist_ok=False)
        for i in [page - 1] if page else range(len(doc)):
            with closing(doc[i]) as sheet:
                path = folder / f"page-{i + 1:03}.png"
                scale = 2160 / max(sheet.get_size())
                sheet.render(scale=scale).to_pil().save(path)
                files.append(str(path.resolve()))
    return dict(images=files)


def cli():
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="action", required=True)
    add = subs.add_parser("import")
    add.add_argument("files", type=Path, nargs="+")
    add.add_argument("--task", default="")
    subs.add_parser("list")
    subs.add_parser("writers", help="Профили локального редактора")
    view = subs.add_parser("view")
    view.add_argument("id")
    view.add_argument("output", type=Path)
    note = subs.add_parser("annotate")
    note.add_argument("json", type=Path, help="Map from page id to structured notes")
    subs.add_parser("schema")
    match = subs.add_parser("match")
    match.add_argument("query", nargs="?", default="")
    check = subs.add_parser("check-math")
    check.add_argument("source", type=Path)
    render = subs.add_parser("render")
    render.add_argument("output", type=Path)
    render.add_argument("--task", default="")
    source = render.add_mutually_exclusive_group()
    source.add_argument("--literal", help="Write this text without using a solver")
    source.add_argument(
        "--text",
        type=Path,
        help="UTF-8 solved text, otherwise solve an equation locally",
    )
    render.add_argument("--paper", choices=["grid", "plain", "lined"])
    render.add_argument("--ink", choices=INKS)
    render.add_argument(
        "--both-inks",
        action="store_true",
        help="Write black and blue PDFs from the same pen strokes",
    )
    render.add_argument("--size", choices=["a4", "a5", "letter", "auto"], default="a4")
    render.add_argument(
        "--preview-pages",
        type=int,
        choices=[0, 1, 2],
        default=2,
        help="Also write the first sheets to NAME.preview.pdf",
    )
    export = subs.add_parser(
        "export", help="Re-export a saved work without running generation"
    )
    export.add_argument("id")
    export.add_argument("output", type=Path)
    export.add_argument("--paper", choices=["grid", "lined", "plain"])
    export.add_argument("--ink", choices=INKS)
    export.add_argument("--size", choices=["a4", "a5", "letter", "auto"])
    export.add_argument("--preview", action="store_true")
    inspect = subs.add_parser("review", help="Render PDF pages for visual checks")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("folder", type=Path)
    inspect.add_argument("--page", type=int)
    render.add_argument("--seed", type=int)
    render.add_argument(
        "--attempts",
        type=int,
        choices=[2, 4, 6],
        default=None,
        help="Variants per phrase in stroke mode, 6 for georg and 2 otherwise",
    )
    style = render.add_mutually_exclusive_group()
    style.add_argument(
        "--style",
        choices=styles.MODELS,
        help="Use a bundled handwriting adapter without the archive",
    )
    style.add_argument("--writer", help="Имя личного профиля из редактора")
    style.add_argument("--adapter", type=Path, help="Свой файл из training.fit_lora")
    style.add_argument("--outlines", action="store_true")
    style.add_argument("--stroke", action="store_true")
    style.add_argument(
        "--fragment",
        type=Path,
        help="Use only this handwriting image, bypass the author archive",
    )

    render.add_argument("--save", action="store_true")
    learn = subs.add_parser("calibrate")
    learn.add_argument("pdf", type=Path)
    learn.add_argument("boxes", type=Path)
    subs.add_parser("vocabulary")
    args = parser.parse_args()
    if args.action == "check-math":
        boxes = pen.preflight(args.source.read_text(encoding="utf-8-sig"))
        return dict(formulas=len(boxes), glyphs=sum(map(len, boxes.values())))
    if args.action == "review":
        return review(args.source, args.folder, args.page)
    if args.action == "export":
        from .main import download
        from fastapi import HTTPException

        try:
            response = download(args.id, args.paper, args.ink, args.size, args.preview)
        except HTTPException as e:
            raise ValueError(str(e.detail)) from e
        with args.output.open("xb") as file:
            file.write(response.body)
        return dict(
            output=str(args.output.resolve()), work_id=args.id, preview=args.preview
        )
    if args.action == "render":
        if args.writer is not None:
            with db() as c:
                match = c.execute("SELECT id FROM writers WHERE name=?", (args.writer,)).fetchone()
                if not match:
                    raise ValueError("Такого профиля нет. Список имён доступен через brc writers.")
                args.style = match[0]
                local_writer = writers.load(c, args.style)
        if args.adapter:
            args.style = "local-adapter"
        args.attempts = args.attempts or (6 if args.style else 2)
        preview = args.output.with_suffix(".preview.pdf")
        alternate = None
        files = [args.output]
        if args.preview_pages:
            files.append(preview)
        if args.both_inks:
            args.ink = args.ink or "black"
            if args.ink not in ("black", "blue"):
                parser.error(
                    "--both-inks совместим только с --ink black или --ink blue"
                )
            other = "blue" if args.ink == "black" else "black"
            second = args.output.with_suffix(f".{other}.pdf")
            second_preview = second.with_suffix(".preview.pdf")
            files.append(second)
            if args.preview_pages:
                files.append(second_preview)
            alternate = dict(
                ink=other,
                output=str(second.resolve()),
                preview=str(second_preview.resolve()) if args.preview_pages else None,
            )
        for path in files:
            if path.exists():
                raise ValueError(f"Файл {path} уже существует. Выберите новое имя.")
        if args.text or args.literal is not None:
            args.task = args.task or "Свой текст"
        elif not args.task:
            parser.error("Нужен --literal, --text или --task")
    if args.action == "import":
        results = []
        for path in args.files:
            log(path.name)
            results.append(
                archive.ingest(db, path.read_bytes(), path.name, args.task, log)
            )
        return results
    if args.action == "schema":
        return archive.Notes.model_json_schema()
    with db() as c:
        if args.action == "writers":
            return writers.listing(c)
        if args.action == "calibrate":
            return {
                "regions": lettering.calibrate(
                    c,
                    args.pdf.read_bytes(),
                    json.loads(args.boxes.read_text(encoding="utf-8")),
                )
            }
        if args.action == "vocabulary":
            return {k: len(v) for k, v in lettering.bank(c).items()}
        if args.action == "view":
            raw = archive.source(c, args.id)
            with args.output.open("xb") as file:
                file.write(raw)
            return str(args.output.resolve())
        if args.action == "annotate":
            bundle = json.loads(args.json.read_text(encoding="utf-8"))
            if not isinstance(bundle, dict) or not bundle:
                raise ValueError("Ожидался объект с идентификаторами страниц")
            for key, notes in bundle.items():
                archive.annotate(c, key, archive.Notes.model_validate(notes), "codex")
            return {"updated": len(bundle)}
        pages = (
            []
            if getattr(args, "fragment", None) or getattr(args, "style", None)
            else archive.list_pages(c)
        )
        if args.action == "list":
            return pages
        if args.action == "match":
            return profile.build(pages, args.query)
        pref = profile.build(pages, args.task)
        refs = (
            archive.references(c, pages, pref["examples"])
            if pages and not args.outlines
            else []
        )
        if args.outlines:
            vocabulary = lettering.bank(c)
    solution = (
        args.literal
        if args.literal is not None
        else args.text.read_text(encoding="utf-8-sig")
        if args.text
        else solver.solve_local(args.task, pref)
    )
    if not args.outlines:
        solution = formulas.normalize(solution)
    seed = secrets.randbelow(2**30) if args.seed is None else args.seed
    extra = {}
    preview_count = 0
    color = args.ink or ("black" if args.fragment or args.style else pref["ink"])
    paper = args.paper or ("plain" if args.style else pref["paper"])

    pen_width = None

    def write_pdfs(sheets, contours, partial):
        targets = [(preview if partial else args.output, color)]
        if alternate:
            targets.append((second_preview if partial else second, other))
        for path, shade in targets:
            data = pdf(sheets, shade, paper, contours, args.size, pen_width=pen_width)
            with path.open("xb") as file:
                file.write(data)
            if partial:
                log("Превью · " + str(path.resolve()))

    def write_preview(sheets, contours=True, complete=False):
        nonlocal preview_count
        if (
            not args.preview_pages
            or preview_count
            or (len(sheets) < args.preview_pages and not complete)
        ):
            return
        selected = sheets[: args.preview_pages]
        write_pdfs(selected, contours, True)
        preview_count = len(selected)

    if args.fragment or args.stroke or args.style:
        refs = (
            local_writer
            if args.writer is not None
            else styles.load_adapter(args.adapter)
            if args.adapter
            else styles.load(args.style)
            if args.style
            else pen.select(
                pen.fragment(args.fragment.read_bytes()) if args.fragment else refs
            )
        )
        pen_width = getattr(refs, "pen_width", None)
        result, warnings, extra = pen.generate(
            solution, refs, log, seed, args.attempts, on_page=write_preview, paper=paper
        )
        extra["fragment"] = bool(args.fragment)
        if args.style:
            extra["style"] = args.style
    elif args.outlines:
        solution = lettering.normalize(solution)
        result, extra = lettering.generate(solution, vocabulary, seed)
        warnings = []
    else:
        result, warnings = ink.generate(solution, refs, log, seed, pref["layout"])
    contours = extra.get("format") == "outlines"
    write_preview(result, contours, complete=True)
    write_pdfs(result, contours, False)
    key = None
    if args.save:
        key = uuid4().hex
        save_work(
            key,
            args.task,
            solution,
            bool(pages or args.fragment or args.style),
            result,
            warnings,
            dict(
                **extra,
                ink=color,
                size=args.size,
                paper=paper,
                seed=seed,
                lines=pref["lines"],
                used=len(refs),
                matches=pref["matches"],
                method="",
                context=False,
                sources=[r["id"] for r in pref["examples"]],
            ),
        )
    return dict(
        output=str(args.output.resolve()),
        work_id=key,
        preview=str(preview.resolve()) if preview_count else None,
        preview_pages=preview_count,
        ink=color,
        alternate=alternate,
        size=args.size,
        **extra,
        pages=len(result),
        seed=seed,
        warnings=warnings,
        source_pages=len(pages),
        used_lines=len(refs),
        solution=solution,
    )


def main():
    try:
        print(json.dumps(cli(), ensure_ascii=False, indent=2))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()
