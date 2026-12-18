import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from pydantic import ValidationError

from app import main, writers
from training import fit_lora
from training.contour import distance


def line(i, label=None):
    x = np.arange(201)
    y = 50 + 25 * np.sin(x * (0.10 + i * 0.003))
    return writers.Line(
        label=label or "слово" + "а" * i, strokes=[np.column_stack([x, y]).tolist()]
    )


class WriterTests(unittest.TestCase):
    def test_large_profile_and_more_probes(self):
        rows = [line(i, "слово" + chr(1072 + i // 32) + chr(1072 + i % 32)) for i in range(64)]
        writers.Enrollment(name="Test", lines=rows)
        for n,m in [(4,1),(7,2),(15,2),(16,4),(31,4),(32,6),(64,6)]:
            fit,dev,_=writers.prepare(rows[:n])
            self.assertEqual((len(fit),len(dev)),(n-m,m))
            self.assertEqual(dev[0][1],rows[n-m].label)
        with self.assertRaises(ValidationError):
            writers.Enrollment(name="Test",lines=rows+[rows[0]])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        loc = patch.object(main, "DATA", Path(tmp.name))
        with main.db() as live:
            schema = [
                r[0]
                for r in live.execute(
                    "SELECT sql FROM sqlite_master WHERE name IN ('writers','writer_options')"
                )
            ]
        loc.start()
        self.addCleanup(loc.stop)
        with main.db() as db:
            for sql in schema:
                db.execute(sql)

    def test_database_closes_on_success_and_rollback(self):
        with main.db() as first:
            first.execute("CREATE TABLE sample (value INTEGER)")
            first.execute("INSERT INTO sample VALUES (1)")
        with self.assertRaises(sqlite3.ProgrammingError):
            first.execute("SELECT 1")
        with self.assertRaisesRegex(ValueError, "abort"):
            with main.db() as second:
                second.execute("INSERT INTO sample VALUES (2)")
                raise ValueError("abort")
        with self.assertRaises(sqlite3.ProgrammingError):
            second.execute("SELECT 1")
        with main.db() as third:
            self.assertEqual(third.execute("SELECT SUM(value) FROM sample").fetchone()[0], 1)

    def test_tablet_and_reviewed_scan(self):
        rows = [line(i) for i in range(7)]
        fit, dev, native = writers.prepare(rows)
        self.assertTrue(native)
        self.assertEqual(len(fit), 5)
        self.assertEqual(len(dev), 2)
        q = fit[0][0]
        self.assertEqual(q[-1, 2], 1)
        self.assertLess(distance(q, q), 0.002)
        scans = [writers.Line(label=word, trace=a.tolist()) for a, word, _ in fit[:4]]
        self.assertFalse(writers.prepare(scans)[2])
        for bad in [
            rows[:3] + [scans[0]],
            rows[:3] + [rows[1]],
            rows[:3] + [rows[3].model_copy(update={"label": "СЛОВО"})],
            rows[:3] + [rows[3].model_copy(update={"label": "x+3"})],
        ]:
            with self.assertRaises(ValueError):
                writers.prepare(bad)

    def test_reject_invalid_geometry_or_imported_weights(self):
        with self.assertRaises(ValidationError):
            writers.Line(label="тест", strokes=[[(0.0, float("nan"))]])
        with self.assertRaises(ValidationError):
            writers.Enrollment(
                name="пример", lines=[line(i) for i in range(4)], model="untrusted"
            )
        for bad in [[[]], [[(0.0, 2.0), (7.0, 2.0)]], [[(0.0, 1.0), (4000.0, 6.0)]]]:
            with self.assertRaises(ValueError):
                writers.tablet_trace(bad)
        self.assertFalse(writers.valid(np.zeros((1200, 3))))

    def test_one_word_does_not_promote_and_average_cannot_hide_regression(self):
        ref = dict(cer=0.1, cosine=0.5, outline=0.15)
        improved = dict(cer=0.1, cosine=0.6, outline=0.14)
        self.assertFalse(fit_lora.prefer_trial(ref, improved, 1))
        self.assertTrue(fit_lora.prefer_trial(ref, improved, 1, exploratory=True))
        self.assertTrue(fit_lora.prefer_trial(ref, improved, 2))
        self.assertFalse(fit_lora.prefer_trial(ref, {**improved, "outline": 0.19}, 2))
        self.assertFalse(
            fit_lora.prefer_trial(
                {**ref, "errors": [0.2, 0]}, {**improved, "errors": [0, 0.2]}, 2
            )
        )

    def test_readable_wins_even_with_larger_outline_error(self):
        bad = dict(cer=1 / 6, cosine=0.66, outline=0.09, errors=[0, 1 / 3])
        good = dict(cer=0, cosine=0.78, outline=0.095, errors=[0, 0])
        self.assertTrue(fit_lora.prefer_trial(bad, good, 2))
        self.assertFalse(fit_lora.prefer_trial(good, bad, 2))
        self.assertFalse(fit_lora.prefer_trial(bad, good, 2, exploratory=True))

    def test_quick_profile_has_no_training_or_alternatives(self):
        payload = writers.Enrollment(
            name="Быстрый", lines=[line(i) for i in range(4)], prompt_only=True
        )

        def score(path, held, seed, preview, attempts):
            self.assertEqual(attempts, 2)
            self.assertEqual(len(held), 1)
            preview[path] = [held[0][0]]
            return dict(cer=0, errors=[0])

        with (
            patch.object(fit_lora, "DEVICE", "cpu"),
            patch.object(fit_lora, "train", side_effect=AssertionError),
            patch.object(fit_lora, "prompt", return_value={}) as build,
            patch.object(fit_lora, "validate"),
            patch.object(writers.ink, "pen_model"),
            patch.object(writers.styles, "load_adapter"),
            patch.object(fit_lora, "evaluate", side_effect=score),
        ):
            result = writers.build(main.db, payload, lambda _: None)
        self.assertEqual(len(build.call_args.args[0]), 3)
        self.assertEqual(result["recommended"], "base")
        self.assertEqual(result["domain"], "tablet")
        self.assertEqual(list(result["samples"]), ["base"])
        main.choose_writer(result["id"], "base")

    def test_save_select_and_delete(self):
        payload = writers.Enrollment(name="Строки", lines=[line(i) for i in range(4)])

        def fake_select(state, dev, folder, preview, compare_scan, progress):
            for name in ("base", "candidate", "scan"):
                p = folder / (name + ".pt")
                p.write_bytes(name.encode())
                preview[p] = [dev[0][0]]
            return folder / "base.pt", dict(selected="prompt", dev=1, domain="tablet")

        with (
            patch.object(fit_lora, "train", return_value={}),
            patch.object(fit_lora, "validate"),
            patch.object(writers.ink, "pen_model"),
            patch.object(fit_lora, "select_profile", side_effect=fake_select),
        ):
            result = writers.build(main.db, payload, lambda _: None)
            with self.assertRaises(ValueError):
                writers.build(main.db, payload, lambda _: None)
        k = result["id"]
        self.assertEqual(result["profile_bytes"], len(b"base"))
        for stage in ("prepare", "fit", "selection"):
            self.assertGreaterEqual(result["cost"][stage + "_seconds"], 0)
        with main.db() as db:
            self.assertTrue(writers.exists(db, k))
            self.assertFalse(writers.exists(db, "../../model.pt"))
            self.assertNotIn(
                "слово", json.dumps(writers.listing(db), ensure_ascii=False)
            )
            self.assertNotIn("samples", writers.listing(db)[0])
        main.choose_writer(k, "lora")
        main.choose_writer(k, "lora")
        with main.db() as db:
            self.assertEqual(writers.listing(db)[0]["profile_bytes"], len(b"candidate"))
        with self.assertRaises(ValueError):
            main.choose_writer(k, "base")
        with main.db() as db:
            self.assertEqual(
                db.execute("SELECT model FROM writers").fetchone()[0], b"candidate"
            )
            self.assertFalse(db.execute("SELECT * FROM writer_options").fetchall())
        main.jobs["draft"] = {"result": result}
        main.delete("writers", k)
        self.assertNotIn("draft", main.jobs)
        with main.db() as db:
            self.assertFalse(writers.listing(db))
            with self.assertRaises(ValueError):
                writers.load(db, k)
