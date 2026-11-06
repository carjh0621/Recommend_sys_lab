"""Checks for ranking math, split leakage, and the actual submission contract."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

from common import Dataset, ranking_metrics, rank_unseen, temporal_split, write_submission


class PipelineTests(unittest.TestCase):
    def test_split_keeps_future_out_of_training(self):
        rows = pd.DataFrame({"u": [0, 1, 0, 0, 1, 0],
                             "i": [0, 2, 1, 2, 3, 3],
                             "time_idx": [0, 1, 3, 1, 0, 2]})
        train, valid = temporal_split(rows, 0.25)
        self.assertEqual(set(train.index) | set(valid.index), set(rows.index))
        self.assertFalse(set(train.index) & set(valid.index))
        for user in valid.u.unique():
            self.assertLess(train.loc[train.u == user, "time_idx"].max(),
                            valid.loc[valid.u == user, "time_idx"].min())

    def test_ndcg_has_rank_discount_and_correct_ideal_denominator(self):
        truth = sparse.csr_matrix(([1, 1], ([0, 0], [2, 3])), shape=(1, 5))
        score = ranking_metrics(np.array([[1, 2, 4]]), truth, [0])
        expected = (1 / np.log2(3)) / (1 + 1 / np.log2(3))
        self.assertAlmostEqual(score["ndcg@3"], expected)
        self.assertEqual(score["recall@3"], 0.5)

    def test_ranking_masks_seen_and_untrained_items(self):
        seen = sparse.csr_matrix([[1, 0, 0, 0], [0, 1, 1, 0]])
        scores = np.array([[100, 2, 3, 1000], [3, 100, 100, 1000]])
        ranked = rank_unseen(scores, seen, topk=1)
        np.testing.assert_array_equal(ranked, [[2], [0]])

    def test_submission_preserves_external_ids_and_test_order(self):
        seen = sparse.csr_matrix([[1, 0, 0, 0], [0, 1, 1, 0]])
        data = Dataset(pd.DataFrame(), pd.DataFrame({"id": [9, 4], "u": [1, 0]}),
                       pd.DataFrame({"id": [9, 4], "recommendations": ["", ""]}),
                       np.array([100, 900]), np.array([10, 30, 70, 90]))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "submission.csv"
            write_submission(data, np.array([[100, 2, 3, 1000], [3, 100, 100, 1000]]),
                             seen, path, topk=1)
            output = pd.read_csv(path)
            self.assertEqual(output.id.tolist(), [9, 4])
            self.assertEqual(output.recommendations.astype(str).tolist(), ["10", "70"])

    def test_negative_sampling_excludes_training_consumption(self):
        from run_neumf import sample_training_pairs
        seen = sparse.csr_matrix([[1, 1, 0, 0], [0, 0, 1, 1]])
        users, items, labels = sample_training_pairs(seen, 4, np.random.default_rng(42))
        negatives = labels == 0
        self.assertEqual(negatives.sum(), seen.nnz * 4)
        self.assertFalse(np.asarray(seen[users[negatives], items[negatives]]).any())


if __name__ == "__main__":
    unittest.main()
