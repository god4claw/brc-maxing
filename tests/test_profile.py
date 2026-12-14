from unittest import TestCase
from unittest.mock import patch
import sqlite3
import tempfile
import json
from pathlib import Path
import numpy as np
from app import archive, profile, solver, ink
from app.document import pdf


def page(i, method, topic="Квадратное уравнение", confidence="high"):
    return dict(
        id=str(i),
        filename="works.pdf",
        page=i,
        origin="codex",
        task="",
        metrics={"pitch": 60 + i, "traces": 3, "margin": 170},
        notes=dict(
            heading="none",
            answer="bare",
            problems=[
                dict(
                    topic=topic,
                    method=method,
                    confidence=confidence,
                    steps=["Проверка"],
                    notation="x",
                    detail="normal",
                )
            ],
        ),
    )


class Methods(TestCase):
    def test_select_previous_method_before_recent_unrelated(self):
        pages = [page(1, "Теорема Виета"), page(2, "По Виету"), page(3, "Дискриминант")]
        pages.extend(
            page(i, "Интегрирование по частям", "Интеграл") for i in range(4, 21)
        )
        pref = profile.build(pages, "x²-8x+15=0")
        self.assertEqual(pref["matches"], 3)
        self.assertEqual(pref["lines"], 60)
        self.assertEqual(pref["layout"]["pitch"], 62)
        self.assertEqual(pref["method"], "vieta")
        ans = solver.solve_local("x²-8x+15=0", pref)
        self.assertIn("Виета", ans)
        self.assertIn("x_1+x_2=8", ans)
        self.assertNotIn("Ответ:", ans)
        self.assertNotIn("Домашняя работа", ans)
        self.assertIn(r"x_1=3,\quad x_2=5", ans)

    def test_alternative_routes_and_fallback(self):
        for method, expected in [
            ("factor", "(x - 3)(x - 5)"),
            ("square", "(x - 4)^2=1"),
            ("discriminant", "дискриминант"),
        ]:
            answer = solver.solve_local("x²-8x+15=0", {"method": method})
            self.assertIn(expected, answer)
            self.assertIn(r"x_1=3,\quad x_2=5", answer)
        answer = solver.solve_local("x²+2=0", {"method": "vieta"})
        self.assertIn("корней нет", answer)
        self.assertNotIn("Виета", answer)

    def test_one_vote_per_page_and_uncertainty(self):
        a, b = page(1, "Теорема Виета"), page(2, "Теорема Виета", confidence="low")
        a["notes"]["problems"] *= 4
        pref = profile.build([a, b], "x^2=1")
        self.assertEqual(pref["votes"], {"vieta": 1})
        self.assertFalse(pref["method"])
        self.assertFalse(profile.build([a, b], "Производная синуса")["examples"])

    @patch.dict("os.environ", {"AI_API_KEY": "test"})
    @patch("app.solver.complete")
    def test_semantic_profile(self, complete):
        record = page(1, "Замена переменной", "Интеграл")
        complete.return_value = json.dumps(record["notes"])
        notes = solver.describe("Задание", b"photo")
        self.assertEqual(notes.problems[0].method, "Замена переменной")
        pref = profile.build([record], "Вычислить интеграл")
        complete.return_value = "Ответ"
        solver.solve_ai("Вычислить интеграл", None, [], pref)
        payload = complete.call_args.args[1][0]["text"]
        self.assertIn("Замена переменной", payload)
        self.assertIn("Проверка", payload)
        self.assertNotIn("works.pdf", payload)
        complete.return_value = "not json"
        with self.assertRaises(ValueError):
            solver.describe("", b"photo")


class Import(TestCase):
    @patch("app.ink.trace_page")
    def test_multi_page_persistence_and_duplicates(self, trace):
        with tempfile.TemporaryDirectory() as root:

            def connect():
                c = sqlite3.connect(Path(root) / "test.sqlite")
                c.row_factory = sqlite3.Row
                c.execute("PRAGMA foreign_keys=ON")
                return c

            with connect() as c:
                c.execute(
                    "CREATE TABLE samples(id TEXT PRIMARY KEY,task TEXT,source BLOB,crop BLOB,ref BLOB,layout TEXT)"
                )
                archive.install(c)
            c.close()
            trace.return_value = (
                [np.ones((120, 3))],
                dict(readings=["Мой текст"], traces=1),
                b"crop",
            )
            raw = pdf([[[[x, 100], [500, 250]]] for x in range(20, 220, 10)])
            report = archive.ingest(connect, raw, "sheets.pdf")
            self.assertEqual(len(report["saved"]), 20)
            again = archive.ingest(connect, raw, "sheets-again.pdf")
            self.assertEqual(len(again["skipped"]), 20)
            self.assertEqual(trace.call_count, 20)
            with connect() as c:
                rows = archive.list_pages(c)
                self.assertEqual(len(archive.references(c, rows, [])), 20)
                key = rows[0]["id"]
                archive.annotate(
                    c,
                    key,
                    archive.Notes.model_validate(page(1, "Виет")["notes"]),
                    "codex",
                )
                self.assertEqual(profile.build(archive.list_pages(c))["analyzed"], 1)
                c.execute("DELETE FROM samples WHERE id=?", (key,))
                self.assertEqual(
                    c.execute("SELECT COUNT(*) FROM page_index").fetchone()[0], 19
                )

            c.close()
            import gc

            gc.collect()  # Release sqlite statement caches before Windows removes the folder.

    def test_geometry_on_paper_with_vertical_margin(self):
        data = next(archive.pages((ink.ROOT / "examples/equation.pdf").read_bytes()))[2]
        _, layout = ink.scan(data)
        self.assertTrue(layout["centered"])
        self.assertLess(abs(layout["margin"] - 145), 12)
        self.assertEqual(layout["ink"], "blue")
        self.assertEqual(layout["paper"], "grid")
