import unittest
from training.public_metrics import compare, summarize


class MetricsTests(unittest.TestCase):
    def fixture(self):
        records = []
        for group, vector in enumerate(([1.0, 0.0], [0.0, 1.0])):
            records.append(dict(reference=group, vectors=[vector]))
            for seed in range(2):
                for name, emb in [("prompt", vector), ("trial", vector[::-1])]:
                    records.append(
                        dict(
                            group=group,
                            method=name,
                            seed=seed,
                            values=[dict(emb=emb, word="тест", cer=0, seconds=0.1)],
                        )
                    )
        return records

    def test_paired_margin(self):
        result = summarize(self.fixture())
        self.assertEqual(result["methods"]["prompt"]["top1"], 1)
        self.assertEqual(result["methods"]["trial"]["top1"], 0)
        self.assertEqual(compare(result, "trial", "prompt")["ci95"], [-2.0, -2.0])

    def test_reject_incomplete_or_misaligned_log(self):
        rows = self.fixture()
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows + [rows[-1]])
        rows[-1]["values"][0]["word"] = "другое"
        with self.assertRaises(ValueError):
            summarize(rows)
