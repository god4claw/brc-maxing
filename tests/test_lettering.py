from unittest import TestCase
import sqlite3
import hashlib

import pypdfium2 as pdfium
from app import archive, lettering, profile, solver
from app.document import pdf


class Outlines(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("CREATE TABLE samples(id TEXT PRIMARY KEY)")
        archive.install(self.db)
        self.pdf = pdf([[[[100, 100], [140, 120], [165, 100]]]], "black", "grid")
        source = next(archive.pages(self.pdf))[2]
        self.db.execute("INSERT INTO samples VALUES ('a')")
        self.db.execute(
            "INSERT INTO page_index(id,digest) VALUES ('a',?)",
            (hashlib.sha256(source).hexdigest(),),
        )
        count = lettering.calibrate(
            self.db, self.pdf, {"1": [["v", 55, 53, 105, 82, 75]]}
        )
        self.assertEqual(count, 1)
        self.bank = lettering.bank(self.db)

    def test_deletion(self):
        self.assertIn("v", self.bank)
        self.db.execute("DELETE FROM samples")
        self.assertEqual(lettering.bank(self.db), {})

    def test_layout(self):
        text = "Задача №1\nРешение:\nv_i ∑_{i=1}^{n−1} x_i^2\n---\n№2\n∏_{i=0}^{n−1}(2^n−2^i)"
        pages, report = lettering.generate(text, self.bank, 5)
        self.assertEqual(report["sampled"], 1)
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages, lettering.generate(text, self.bank, 5)[0])
        coords = [p for page in pages for path in page for p in path]
        self.assertTrue(all(0 <= x < 827 and 0 <= y < 1070 for x, y in coords))
        with pdfium.PdfDocument(pdf(pages, "black", "grid", True)) as doc:
            self.assertEqual(len(doc), 2)
            self.assertEqual(doc[0].get_size(), (612, 792))

    def test_local_equations(self):
        for task in (solver.DEMO, "2x+1=0", "x^2-2=0", "x^2+2=0"):
            text = lettering.normalize(solver.solve_local(task, {}))
            self.assertNotIn("\\", text)
            self.assertTrue(lettering.generate(text, self.bank)[0])

    def test_unsupported(self):
        for value in ("x_", "x_{1", "x_{}", "x^ 2", "---", r"\unknown", "строка\n🎹"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                lettering.generate(value, self.bank)

    def test_semantics(self):
        def row(i, topic):
            return dict(
                id=str(i),
                filename="a",
                page=i,
                origin="codex",
                task="",
                metrics={},
                notes={"problems": [{"topic": topic}]},
            )

        pages = [
            row(1, "Семейство подмножеств с равными пересечениями"),
            row(2, "Графы"),
            row(3, "Двоичные интервалы"),
            row(4, "Линейная независимость"),
        ]
        for query, winner, related in [
            ("Подмножества с равными пересечениями", 1, False),
            ("Дан граф. Раскраски ребер", 2, False),
            ("Кнопки и лампочки", 4, True),
            ("Пересечения не сравнимы по модулю 3", 1, True),
        ]:
            results = profile.rank(pages, query)
            self.assertEqual(results[0]["page"], winner)
            self.assertEqual(results[0]["related"], related)
            self.assertNotIn(3, [r["page"] for r in results])
