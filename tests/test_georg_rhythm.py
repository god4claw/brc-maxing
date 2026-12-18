from unittest import TestCase

import numpy as np

from app import script, styles


class GeorgRhythmTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.style = styles.load("georg")

    def draw(self, text, seed=151, georg=True):
        s = self.style
        err, paths, _ = script.render(
            s.script, text, s.spacing, seed, 6, s.variation, flow=True, georg=georg
        )
        self.assertLess(err, 1)
        return paths

    def test_spacing_and_height_vary_within_runs(self):
        # The letter о has one outline and no outgoing connection.
        widths, heights, gaps = [], [], []
        for seed in range(24):
            paths = self.draw("оооооо", seed)
            self.assertEqual(len(paths), 6)
            widths.append([np.ptp(p[:, 0]) for p in paths])
            heights.append([np.ptp(p[:, 1]) for p in paths])
            gaps.extend(b[:, 0].min() - a[:, 0].max() for a, b in zip(paths, paths[1:]))
        self.assertGreater(np.std(gaps), 0.045)
        for spans in [widths, heights]:
            relative = np.std(spans, axis=1) / np.mean(spans, axis=1)
            self.assertGreater(np.median(relative), 0.09)
            self.assertLess(np.median(relative), 0.23)

    def test_smoothing_removes_kinks_and_retains_endpoints(self):
        x = np.arange(30) * 0.05
        path = np.column_stack((x, np.where(np.arange(30) % 2, 0.018, -0.018)))
        p = script.soften(path)
        np.testing.assert_array_equal(p[[0, -1]], path[[0, -1]])
        self.assertLess(np.abs(p[5:-5, 1]).max(), 0.006)
        self.assertTrue(np.all(np.diff(p[:, 0]) > 0))

    def test_replay_and_numeric_tokens(self):
        for text in ["тогда", "непрерывность", "Чётная функция", "№12", "127,5"]:
            a = self.draw(text)
            b = self.draw(text, georg=any(c.isalpha() for c in text))
            self.assertEqual(len(a), len(b))
            for u, v in zip(a, b):
                np.testing.assert_array_equal(u, v)
                self.assertLessEqual(
                    np.linalg.norm(np.diff(u, axis=0), axis=1).max(), 0.130001
                )

    def test_shoulders_and_crossbar_survive_filter(self):
        for seed in range(25):
            for letter in ("м", "М"):
                (stroke,) = self.draw(letter, seed)
                y = stroke[:, 1]
                tops = np.flatnonzero(np.diff(np.sign(np.diff(y))) > 0) + 1
                self.assertEqual(len(tops), 2)
                self.assertGreater(y[tops[0] : tops[1]].max() - y[tops].max(), 0.25)
            bar, stem = self.draw("т", seed)
            self.assertLess(np.linalg.norm(bar - stem[0], axis=1).min(), 0.06)
            self.assertGreater(np.ptp(bar[:, 0]), 2 * np.ptp(bar[:, 1]))

    def test_low_entry_is_one_stroke_and_space_lifts_pen(self):
        connected = sum(len(self.draw("им", i)) == 1 for i in range(30))
        self.assertGreater(connected, 15)
        self.assertTrue(all(len(self.draw("и м", i)) == 2 for i in range(30)))
