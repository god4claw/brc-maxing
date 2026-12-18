"""Exercise the installed skill, outside the project, without opening a user's archive."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pypdfium2 as pdfium


def check(launcher, style="georg"):
    text = r"""Задача №1
Проверим решение.
  $\int_0^1\frac{2x}{1+x^2}\,dx=\ln 2$
---
Задача №2
  $x_1^2=4$
---
Ответ получен."""
    with tempfile.TemporaryDirectory(prefix="brc ") as tmp:
        folder = Path(tmp)
        source = folder / "Текст для проверки.txt"
        source.write_text(text, encoding="utf-8")
        raw = subprocess.check_output(
            [
                "/bin/bash",
                launcher,
                "--device",
                "cpu",
                "render",
                "Проверка.pdf",
                "--style",
                style,
                "--paper",
                "grid",
                "--text",
                source.name,
                "--seed",
                "923",
            ],
            env=dict(os.environ, BRS_DATA_DIR=str(folder / "data")),
            cwd=folder,
            encoding="utf-8",
        )
        result = json.loads(raw)
        expected = dict(
            style=style,
            source_pages=0,
            attempts=6,
            solution=text,
            pages=3,
            preview_pages=2,
            warnings=[],
        )
        for name, value in expected.items():
            if result.get(name) != value:
                raise SystemExit(
                    f"Проверка {style} не пройдена. Поле {name}: {result.get(name)}"
                )
        with (
            pdfium.PdfDocument(result["preview"]) as preview,
            pdfium.PdfDocument(result["output"]) as full,
        ):
            if len(preview) != 2 or len(full) != 3:
                raise SystemExit("Неполный PDF.")
            for i, page in enumerate(full):
                pixels = page.render().to_numpy().copy()
                if (pixels.max(axis=2) < 100).sum() < 30:
                    raise SystemExit(f"Нет текста на листе {i + 1}.")
                if i < 2 and (pixels != preview[i].render().to_numpy().copy()).any():
                    raise SystemExit("Превью отличается от полного PDF.")
    print(f"{style} готов. Проверены текст, формулы, превью и полный PDF на трёх листах.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).absolute(), sys.argv[2] if len(sys.argv) > 2 else "georg")
