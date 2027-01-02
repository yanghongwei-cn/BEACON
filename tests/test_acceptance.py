"""
Offline unit tests for the Critic acceptance criterion (src/acceptance.py).
Run: python -m unittest tests/test_acceptance.py
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.acceptance import evaluate_scores, get_thresholds


def judges(*scores):
    return [{"judge_model": f"judge{i}", "score": s} for i, s in enumerate(scores, 1)]


class TestAcceptance(unittest.TestCase):
    def test_round_2_example_rejected(self):
        # Mean 8.94 but one judge at 8.0 -> rejected (SI Text 6, Round 2)
        v = evaluate_scores(judges(9.5, 10.0, 8.6, 9.5, 8.0, 8.5, 8.5))
        self.assertAlmostEqual(v["avg_score"], 62.6 / 7)
        self.assertFalse(v["accepted"])
        self.assertIn("lowest individual score", v["reason"])

    def test_round_3_example_accepted(self):
        # Mean 9.21 and every judge >= 8.5 -> accepted (SI Text 6, Round 3)
        v = evaluate_scores(judges(9.5, 10.0, 8.6, 9.2, 9.5, 8.5, 9.2))
        self.assertTrue(v["accepted"])
        self.assertEqual(v["min_score"], 8.5)

    def test_mean_below_threshold(self):
        v = evaluate_scores(judges(8.5, 8.5, 8.4))
        self.assertFalse(v["accepted"])
        self.assertIn("mean score", v["reason"])

    def test_failed_judge_blocks_acceptance(self):
        d = judges(9.0, 9.0, 9.0)
        d.append({"judge_model": "broken", "score": None, "parse_failed": True})
        v = evaluate_scores(d)
        self.assertFalse(v["accepted"])
        self.assertEqual(v["failed_judges"], ["broken"])
        # A failed judge is not counted as a 0 in the mean
        self.assertEqual(v["avg_score"], 9.0)

    def test_empty(self):
        self.assertFalse(evaluate_scores([])["accepted"])

    def test_thresholds_from_config(self):
        self.assertEqual(get_thresholds({}), (8.5, 8.5))
        cfg = {"critic": {"acceptance": {"mean_threshold": 8.0, "individual_threshold": 7.0}}}
        self.assertEqual(get_thresholds(cfg), (8.0, 7.0))
        v = evaluate_scores(judges(8.0, 7.5), *get_thresholds(cfg))
        self.assertFalse(v["accepted"])  # mean 7.75 < 8.0


if __name__ == "__main__":
    unittest.main()
