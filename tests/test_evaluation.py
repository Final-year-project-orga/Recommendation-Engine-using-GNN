"""Unit tests for the evaluation pipeline (Person 4)."""

import unittest
from reccomendation_engine.evaluation.precision import precision_at_k
from reccomendation_engine.evaluation.recall import recall_at_k
from reccomendation_engine.evaluation.ndcg import ndcg_at_k


class TestEvaluationMetrics(unittest.TestCase):
    def test_precision_at_k(self):
        recs = ["G1", "G2", "G3", "G4", "G5"]
        relevant = {"G1", "G3", "X1"}
        p = precision_at_k(recs, relevant, k=5)
        self.assertAlmostEqual(p, 2.0 / 5.0)

    def test_recall_at_k(self):
        recs = ["G1", "G2", "G3", "G4", "G5"]
        relevant = {"G1", "G3", "X1"}
        r = recall_at_k(recs, relevant, k=5)
        self.assertAlmostEqual(r, 2.0 / 3.0)

    def test_ndcg_at_k(self):
        recs = ["G1", "G2", "G3", "G4", "G5"]
        relevant = {"G1", "G3"}
        n = ndcg_at_k(recs, relevant, k=5)
        self.assertGreater(n, 0.0)
        self.assertLessEqual(n, 1.0)


if __name__ == "__main__":
    unittest.main()
