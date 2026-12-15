import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pypdfium2 as pdfium
from app import cli, document, main, pen


class PreviewForExport(TestCase):
    def test_preview_follows_the_real_pagination(self):
        snapshots = []
        with patch.object(pen, "Writer") as writer:
            w = writer.return_value
            w.refs = w.metrics = []
            w.rng = np.random.default_rng(42)
            w.spacing = None
            w.part.return_value = (
                [np.array([[0.0, 0.0], [8.0, 1.0], [12.0, 0.0]])],
                False,
            )
            pages, _, _ = pen.generate(
                "Строка\n" * 65, [], lambda _: None, 42, on_page=snapshots.append
            )
        self.assertEqual(len(pages), 3)
        self.assertEqual(snapshots, [pages[:1], pages[:2]])
        self.assertIs(snapshots[1][0], pages[0])
        self.assertEqual(w.part.call_count, 65)

    def test_final_line_fits_before_preview_and_preserves_shapes(self):
        def generate(count):
            snapshots = []
            with patch.object(pen, "Writer") as writer:
                w = writer.return_value
                w.refs = w.metrics = []
                w.rng = np.random.default_rng(42)
                w.spacing = None
                w.part.return_value = (
                    [np.array([[0.0, 0.0], [8.0, 1.0], [12.0, 0.0]])],
                    False,
                )
                pages, _, meta = pen.generate(
                    "Строка\n" * count + "---\nОтвет",
                    [],
                    lambda _: None,
                    42,
                    on_page=snapshots.append,
                )
            self.assertEqual(pages[:2], snapshots[-1])
            self.assertEqual(len(meta["proof_rows"]), count + 1)
            return pages

        regular = generate(26)
        tight = generate(27)
        self.assertEqual(list(map(len, tight)), [27, 1])
        for before, after in zip(regular[0], tight[0]):
            np.testing.assert_allclose(
                np.diff(before, axis=0), np.diff(after, axis=0), atol=0.011
            )
        self.assertLessEqual(max(y for path in tight[0] for _, y in path), 1059)
        self.assertEqual(len(generate(31)), 3)

    def test_long_pasted_solution_is_not_truncated(self):
        from fastapi.testclient import TestClient

        client = TestClient(main.app)
        text = "Задача №1\n" + "Длинная строка.\n" * 400 + "Конец"

        def send(body, stroke=True):
            return client.post(
                "/api/jobs",
                headers={"x-brs": "1"},
                data={
                    "personal": "true",
                    "stroke": str(stroke).lower(),
                    "mode": "solution",
                    "task": body,
                },
            )

        with patch.object(main.worker, "submit") as submit:
            reply = send(text)
            self.assertEqual(reply.status_code, 200)
            main.jobs.pop(reply.json()["id"])
            self.assertEqual(submit.call_args.args[2], text)
            self.assertEqual(send(text, False).status_code, 400)
            self.assertEqual(send(text + "а" * 12000).status_code, 422)
            submit.assert_called_once()

    def test_running_preview_then_saved_work(self):
        key = "preview_test"
        pages = [[[[10.0, 10.0], [20.0, 20.0], [20.0, 10.0]]]] * 3

        def generate(*args, on_page, paper):
            self.assertEqual(paper, "grid")
            on_page(pages[:1])
            self.assertEqual(main.status(key)["ready"], 1)
            self.assertEqual(main.work(key, True)["pages"], pages[:1])
            on_page(pages[:2])
            self.assertEqual(main.status(key)["ready"], 2)
            self.assertEqual(
                len(pdfium.PdfDocument(main.download(key, preview=True).body)), 2
            )
            return pages, [], {"format": "outlines"}

        try:
            with (
                patch.object(
                    pen, "fragment", return_value=[(np.ones((50, 3)), "фраза")]
                ),
                patch.object(pen, "generate", generate),
                patch.object(main, "save_work") as save,
            ):
                main.run(
                    key,
                    "Текст",
                    "solution",
                    True,
                    None,
                    False,
                    False,
                    stroke=True,
                    fragment=b"sample",
                    size="a5",
                )
                self.assertEqual(main.status(key)["status"], "done")
                self.assertNotIn(key, main.previews)
                self.assertEqual(save.call_args.args[4], pages)
        finally:
            main.jobs.pop(key, None)

    def test_matching_pdf_sizes_and_ink(self):
        pages = [
            [[[17, 25], [350, 680], [100, 330]]],
            [[[30, 60], [380, 190], [410, 40]]],
            [[[2, 5], [120, 300], [50, 15]]],
        ]
        for outlines in (True, False):
            for size, dims in document.SIZES.items():
                with self.subTest(outlines=outlines, size=size):

                    def render(rows):
                        return pdfium.PdfDocument(
                            document.pdf(rows, "green", "grid", outlines, size)
                        )

                    with render(pages) as full, render(pages[:2]) as proof:
                        self.assertEqual((len(proof), len(full)), (2, 3))
                        np.testing.assert_allclose(full[0].get_size(), dims, atol=0.02)
                        for i in range(2):
                            np.testing.assert_array_equal(
                                proof[i].render().to_numpy(),
                                full[i].render().to_numpy(),
                            )

    def test_skill_writes_early_and_never_overwrites(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "result.pdf"
            preview = out.with_suffix(".preview.pdf")

            def generate(*args, on_page, paper):
                self.assertEqual(paper, "grid")
                pages = [[[[12, 34], [100, 200], [14, 58]]]] * 3
                on_page(pages[:2])
                self.assertTrue(preview.exists())
                self.assertFalse(out.exists())
                return pages, [], {"format": "outlines"}

            argv = [
                "brc",
                "render",
                str(out),
                "--literal",
                "Проверка",
                "--fragment",
                str(Path(__file__)),
                "--paper",
                "grid",
                "--size",
                "letter",
            ]
            with (
                patch("sys.argv", argv),
                patch.object(
                    pen, "fragment", return_value=[(np.ones((50, 3)), "фраза")]
                ),
                patch.object(pen, "generate", generate),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                meta = cli.cli()
                self.assertEqual(meta["preview_pages"], 2)
                self.assertEqual(meta["pages"], 3)
                with pdfium.PdfDocument(str(out)) as doc:
                    self.assertEqual(doc[0].get_size(), (612, 792))
                with self.assertRaises(ValueError):
                    cli.cli()


class WordSpacing(TestCase):
    def test_only_advance_after_lifts_changes(self):
        points = np.array([[0, 0], [1, 1], [3, 0], [4, 1], [7, 0], [8, 1]], float)
        pen_up = np.array([0, 1, 0, 1, 0, 1])
        text = "два разных слова"
        self.assertEqual(pen.word_gaps(points, pen_up, text), [(2, 2), (4, 3)])
        adapted = pen.space_words(points, pen_up, text, 2.5)
        np.testing.assert_allclose(
            np.diff(adapted, axis=0)[::2], np.diff(points, axis=0)[::2]
        )
        self.assertAlmostEqual(adapted[2, 0], 3.325)
        np.testing.assert_allclose(adapted[-1], points[-1])
        for s, pen_state, target in [
            (text, pen_up, None),
            ("слово", pen_up, 2),
            (text, pen_up * 0, 2),
        ]:
            np.testing.assert_array_equal(
                pen.space_words(points, pen_state, s, target), points
            )
