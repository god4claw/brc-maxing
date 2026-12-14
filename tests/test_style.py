from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from tempfile import TemporaryDirectory
from fastapi.testclient import TestClient
from app import main, styles, cli, pen


class NamedStyle(TestCase):
    def test_artifact_and_profile(self):
        style = styles.load("georg")
        self.assertEqual(len(style), 6)
        self.assertLess(style.weight, 1)
        self.assertAlmostEqual(style.profile().orientation.sum(), 1, places=5)
        self.assertEqual(style.profile().n, len(style))
        with self.assertRaises(ValueError):
            styles.load("../georg")

    def test_cli_uses_only_style(self):
        with TemporaryDirectory() as d:
            args = [
                "brc",
                "render",
                str(Path(d) / "georg.pdf"),
                "--literal",
                "Проверка",
                "--style",
                "georg",
                "--save",
            ]
            with (
                patch("sys.argv", args),
                patch.object(cli.archive, "list_pages", side_effect=AssertionError),
                patch.object(
                    pen,
                    "generate",
                    return_value=(
                        [[[[0, 0], [4, 2], [6, 1]]]],
                        [],
                        {"format": "outlines"},
                    ),
                ) as render,
                patch.object(cli, "save_work") as save,
            ):
                meta = cli.cli()
                self.assertEqual(meta["style"], "georg")
                self.assertEqual(meta["source_pages"], 0)
                self.assertEqual(meta["ink"], "black")
                self.assertEqual(save.call_args.args[-1]["paper"], "plain")
                self.assertEqual(render.call_args.args[4], 6)
                self.assertIsInstance(render.call_args.args[1], styles.Style)
                self.assertTrue(Path(meta["preview"]).exists())
                self.assertTrue(Path(meta["output"]).exists())

    def test_web_does_not_mix_sources(self):
        client = TestClient(main.app)
        with patch.object(main.worker, "submit") as submit:

            def post(**fields):
                return client.post(
                    "/api/jobs",
                    data=dict(mode="solution", task="Строка", **fields),
                    headers={"X-BRS": "1"},
                )

            self.assertEqual(post(style="other").status_code, 422)
            self.assertEqual(post(style="georg", outlines=True).status_code, 400)
            r = post(style="georg", context=True)
            self.assertEqual(r.status_code, 200)
            key = r.json()["id"]
            try:
                with (
                    patch.object(
                        main.archive, "list_pages", side_effect=AssertionError
                    ),
                    patch.object(pen, "generate", return_value=([], [], {})),
                    patch.object(main, "save_work") as save,
                ):
                    fn, *params = submit.call_args.args
                    self.assertEqual(params[-5], 6)
                    self.assertEqual(params[-3], "plain")
                    fn(*params)
                    self.assertEqual(main.status(key)["status"], "done")
                    report = save.call_args.args[-1]
                    self.assertEqual(report["style"], "georg")
                    self.assertEqual(report["sources"], [])
                    self.assertFalse(report["context"])
            finally:
                main.jobs.pop(key, None)

    def test_digit_cannot_cross_previous_digit(self):
        import numpy as np
        from app.style_math import GeorgFormula

        composer = object.__new__(GeorgFormula)
        composer.stats = {"pushed": 0}
        composer._integer = True
        paths = [np.array([[22.0, 3.0, 1.0], [29.0, 80.0, 1.0]])]
        composer._push_right(paths, [(20, 2, 42, 75)])
        self.assertGreater(paths[0][0, 0], 42)
        self.assertAlmostEqual(np.diff(paths[0][:, 0])[0], 7.0)
