import os
from unittest import TestCase
from unittest.mock import patch
from PIL import Image
from io import BytesIO
import numpy as np
from app import solver, ink
from app.document import pdf


class Equations(TestCase):
    def test_examples(self):
        for question, answer in [
            (solver.DEMO, r"x_1=2,\quad x_2=3"),
            ("2х+10=0", "x=-5"),
            ("(x+2)^2=0", "x=-2"),
            ("5x = 5x", "любое число"),
            ("x=x+1", "решений нет"),
            ("x²+4=0", "Действительных корней нет"),
            ("x/2=1", "x=2"),
            ("x^2=2", r"\sqrt{2}"),
        ]:
            with self.subTest(question=question):
                self.assertIn(answer, solver.solve_local(question))

    def test_invalid_inputs(self):
        for question in [
            "",
            "x^3=0",
            "y=0",
            "x/0=1",
            "x + 1 1=0",
            "x=2=3",
            "x=1/0",
            "x=2**12345678",
            "x=__import__('os')",
            "x=()",
        ]:
            with self.subTest(question=question), self.assertRaises(ValueError):
                solver.solve_local(question)

    def test_batch(self):
        answer = solver.solve_local("x+5=3\n2x=12")
        self.assertIn("x=-2", answer)
        self.assertIn("x=6", answer)
        self.assertEqual(answer.count("Домашняя работа"), 1)

    @patch.dict(
        os.environ, {"AI_API_KEY": "test", "AI_BASE_URL": "http://localhost:9000/v1"}
    )
    @patch("app.solver.httpx.post")
    def test_ai_request(self, post):
        post.return_value.json.return_value = {
            "choices": [{"message": {"content": r"Ответ: \(a=1\)"}}]
        }
        result = solver.solve_ai("Задача", b"photo", [("Пример", b"sample")])
        self.assertEqual(result, "Ответ: $a=1$")
        content = post.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertEqual([x["type"] for x in content], ["text", "image_url"] * 2)
        self.assertEqual(
            post.call_args.args[0], "http://localhost:9000/v1/chat/completions"
        )


class Pages(TestCase):
    def test_multipage(self):
        stroke = np.array([[0, 0], [1, -1], [200, 0]])
        pages = ink.arrange([("Текст", [stroke])] * 70)
        self.assertGreater(len(pages), 1)
        self.assertEqual(sum(map(len, pages)), 70)
        for page in pages:
            points = np.concatenate(page)
            self.assertTrue((points >= 0).all())
            self.assertTrue((points <= [ink.W, ink.H]).all())
        self.assertTrue(pdf(pages, "purple", "lined").startswith(b"%PDF-"))

    def test_invalid_photo(self):
        with self.assertRaises(ValueError):
            ink.photo(b"not an image")
        buf = BytesIO()
        Image.new("RGB", (800, 800), "white").save(buf, "PNG")
        with self.assertRaises(ValueError):
            ink.extract(ink.photo(buf.getvalue()))
