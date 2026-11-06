"""Shared data split, full-catalog evaluation, and submission checks for HW2."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Dataset:
    interactions: pd.DataFrame
    test: pd.DataFrame
    sample: pd.DataFrame
    user_ids: np.ndarray
    item_ids: np.ndarray

    @property
    def shape(self):
        return len(self.user_ids), len(self.item_ids)

    def matrix(self, rows):
        # Every observed rating represents consumption, regardless of its value.
        return sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows.u, rows.i)),
            shape=self.shape,
        )


def load_data(data_dir=ROOT):
    data_dir = Path(data_dir)
    rows = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    if not {"userId", "movieId", "rating", "time_idx"}.issubset(rows.columns):
        raise ValueError("train.csv requires userId, movieId, rating, time_idx")
    if rows.empty or rows.isna().any().any():
        raise ValueError("Training data must be nonempty without missing values")
    if rows.duplicated(["userId", "movieId"]).any():
        raise ValueError("Duplicate user/item pairs need an explicit aggregation rule")
    if rows.duplicated(["userId", "time_idx"]).any():
        raise ValueError("time_idx must order each user's interactions uniquely")
    if test.id.duplicated().any() or not test.id.equals(sample.id):
        raise ValueError("test/sample ids must be unique and match in order")
    user_ids = np.sort(rows.userId.unique())
    item_ids = np.sort(rows.movieId.unique())
    if not test.userId.isin(user_ids).all():
        raise ValueError("Test includes users without training history")
    # Vocabulary uses known IDs only; validation interactions never enter a fit.
    rows["u"] = pd.Index(user_ids).get_indexer(rows.userId)
    rows["i"] = pd.Index(item_ids).get_indexer(rows.movieId)
    test["u"] = pd.Index(user_ids).get_indexer(test.userId)
    return Dataset(rows, test, sample, user_ids, item_ids)


def temporal_split(rows, valid_ratio=0.2):
    if not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio must be between 0 and 1")
    ordered = rows.sort_values(["u", "time_idx"], kind="stable")
    counts = ordered.groupby("u")["i"].transform("size")
    # Leave at least one training interaction; singleton users have no validation.
    n_valid = np.minimum(np.ceil(counts * valid_ratio).astype(int), counts - 1)
    position = ordered.groupby("u").cumcount()
    is_valid = position >= counts - n_valid
    train, valid = ordered.loc[~is_valid].copy(), ordered.loc[is_valid].copy()
    if valid.empty:
        raise ValueError("No validation interactions after splitting")
    return train, valid


def rank_unseen(scores, seen, topk=20):
    """Rank all eligible items; equal scores favor the smaller mapped item ID."""
    scores = np.array(scores, dtype=np.float64, copy=True)
    if scores.shape != seen.shape:
        raise ValueError("Score and history shapes do not match")
    if not np.isfinite(scores).all():
        raise ValueError("Model produced non-finite scores")
    eligible = np.broadcast_to(seen.getnnz(axis=0) > 0, scores.shape).copy()
    users, items = seen.nonzero()
    eligible[users, items] = False
    if np.any(eligible.sum(axis=1) < topk):
        raise ValueError("Fewer than topk unseen, trained items for a user")
    scores[~eligible] = -np.inf
    return np.argsort(-scores, axis=1, kind="stable")[:, :topk]


def ranking_metrics(recommendations, truth, users):
    """Binary NDCG/Recall averaged per user, with all held-out items in IDCG."""
    k = recommendations.shape[1]
    discount = 1 / np.log2(np.arange(2, k + 2))
    ndcg, recall = [], []
    for user, ranked in zip(users, recommendations):
        relevant = truth.indices[truth.indptr[user]:truth.indptr[user + 1]]
        if not len(relevant):
            continue
        hits = np.isin(ranked, relevant)
        ndcg.append(float((hits * discount).sum() / discount[:min(k, len(relevant))].sum()))
        recall.append(float(hits.sum() / len(relevant)))
    if not ndcg:
        raise ValueError("No users have validation targets")
    return {f"ndcg@{k}": float(np.mean(ndcg)),
            f"recall@{k}": float(np.mean(recall)), "evaluated_users": len(ndcg)}


def evaluate(scores, seen, truth, topk=20):
    # Rank against every item fitted in this split, without sampled negatives.
    recommendations = rank_unseen(scores, seen, topk)
    users = np.flatnonzero(truth.getnnz(axis=1))
    return ranking_metrics(recommendations[users], truth, users)


def write_submission(data, scores, seen, path, topk=20):
    ranked = rank_unseen(scores, seen, topk)[data.test.u.to_numpy()]
    result = pd.DataFrame({
        "id": data.test.id,
        "recommendations": [" ".join(map(str, data.item_ids[row])) for row in ranked],
    })
    if list(result.columns) != list(data.sample.columns) or not result.id.equals(data.sample.id):
        raise ValueError("Submission does not match the sample schema/order")
    for user, items in zip(data.test.u, ranked):
        if len(set(items)) != topk or seen[user][:, items].nnz:
            raise ValueError("Submission contains duplicate or previously consumed items")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(path, index=False)
    print(f"Saved {path}: {len(result)} users, {topk} unseen items each", flush=True)


def save_json(path, result):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def split_summary(data, train, valid):
    known = set(train.i)
    return {
        "users": data.shape[0], "catalog_items": data.shape[1],
        "train_interactions": len(train), "validation_interactions": len(valid),
        "validation_cold_item_interactions": int((~valid.i.isin(known)).sum()),
        "split": "per-user last ceil(n * valid_ratio), keeping >=1 training interaction",
        "feedback": "binary consumption: every observed rating is a positive",
        "evaluation": "full trained catalog, seen items masked, binary NDCG@20",
    }
