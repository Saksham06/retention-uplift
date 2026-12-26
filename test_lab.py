import unittest
import run


class Checks(unittest.TestCase):
    def test_effect(self):
        import numpy as np
        self.assertEqual(run.estimate(np.array([1, 0, 0, 0]), np.array([1, 1, 0, 0]))["difference_pp"], 50)

    def test_target_leakage(self):
        self.assertFalse({"segment", "spend", "visit", "conversion"} & set(run.FEATURES))

    def test_budget(self):
        import numpy as np
        self.assertEqual(run.top(np.arange(12)).tolist(), [11, 10, 9])
