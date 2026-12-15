"""Tests for tao-kit simulation + scaffolding. Run: python3 -m unittest discover -s tests -v"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from taokit import _residual_distance, cmd_check, cmd_new, score_output, simulate  # noqa: E402


class TestScoring(unittest.TestCase):
    def test_perfect_output_scores_one(self):
        self.assertAlmostEqual(score_output([1.0, 2.0], [1.0, 2.0]), 1.0)

    def test_bad_output_scores_zero(self):
        self.assertEqual(score_output([10.0, 10.0], [0.0, 0.0]), 0.0)

    def test_distance_identical(self):
        self.assertAlmostEqual(_residual_distance([1, 2, 3], [1, 2, 3]), 0.0)

    def test_distance_independent_noise(self):
        # Independent residuals sit near ~1.1x scale, far above the 0.35
        # copy threshold; near-copies sit near ~0.1x scale.
        self.assertGreater(_residual_distance([0.05, -0.04, 0.06], [-0.05, 0.03, -0.07]), 0.35)
        self.assertLess(_residual_distance([0.05, -0.04, 0.06], [0.051, -0.039, 0.061]), 0.35)


class TestSimulation(unittest.TestCase):
    def test_deterministic(self):
        a = simulate(rounds=10, seed=7)
        b = simulate(rounds=10, seed=7)
        self.assertEqual(a, b)

    def test_emissions_sum_to_rounds(self):
        r = simulate(rounds=20, seed=42)
        total = sum(m["emission"] for m in r["miners"])
        self.assertAlmostEqual(total, 20.0, places=3)

    def test_copier_earns_less_than_honest(self):
        r = simulate(rounds=30, seed=42)
        by_behaviour = {m["behaviour"]: m["emission"] for m in r["miners"]}
        self.assertLess(by_behaviour["copier"], by_behaviour["honest"])
        self.assertGreater(r["copy_flags"], 0)

    def test_low_effort_earns_least(self):
        r = simulate(rounds=30, seed=42)
        by_behaviour = {m["behaviour"]: m["emission"] for m in r["miners"]}
        self.assertLess(by_behaviour["low_effort"], by_behaviour["honest"])


class TestScaffold(unittest.TestCase):
    def test_new_and_check(self):
        tmp = tempfile.mkdtemp()
        cwd = os.getcwd()
        try:
            os.chdir(tmp)
            self.assertEqual(cmd_new("demo-subnet"), 0)
            self.assertTrue(os.path.exists("demo-subnet/miner.py"))
            self.assertEqual(cmd_check("demo-subnet"), 0)
        finally:
            os.chdir(cwd)
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()
