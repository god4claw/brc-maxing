import unittest
from unittest.mock import patch

import numpy as np

from app import cursive, letter_flow, styles


class LetterFlowTests(unittest.TestCase):
    def test_limit_correction_for_narrow_glyph(self):
        points = np.array([[0, -1], [0, -0.5], [0, 0]], dtype=float)
        change = letter_flow.deformation(points, points * 100)
        self.assertTrue(np.isfinite(change).all())
        self.assertLessEqual(np.max(abs(change)), 0.075)
        self.assertGreater(np.linalg.det(np.eye(2) + change), 0)

    def test_join_never_reverses(self):
        line = np.array([[-0.4, 0.1], [0.0, 0.0]])
        for end in ([-0.2, 0.0], [0.3, -1.0], [2, 0]):
            self.assertIs(letter_flow.join(line, np.array(end)), line)
        joined = letter_flow.join(line, np.array([0.3, -0.2]))
        np.testing.assert_allclose(joined[-1], [0.3, -0.2])
        self.assertTrue((np.diff(joined[:, 0]) > 0).all())

    @unittest.skipUnless(styles.WORD_PROFILE.is_file(), "private weights")
    def test_compound_and_long_words(self):
        st = styles.load("matvey-word")
        if st.body_script is None:
            self.skipTest("old private profile")
        with patch.object(letter_flow, "compose", wraps=letter_flow.compose) as spy:
            text = "«чётной», из-за последовательности."
            a = cursive.generate(st, text, 944, 6)
            self.assertEqual(
                {call.args[1] for call in spy.call_args_list},
                {"чётной", "из", "за", "последовательности"},
            )
            self.assertLess(a[0], 1)
            b = cursive.generate(st, text, 944, 6)
            np.testing.assert_array_equal(np.vstack(a[1]), np.vstack(b[1]))
