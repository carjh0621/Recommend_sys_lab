"""Q1: ItemKNN cosine similarity, validation tuning, then full-data refit."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse

from common import (ROOT, evaluate, load_data, save_json, split_summary,
                    temporal_split, write_submission)


class ItemKNN:
    def __init__(self, k=100):
        self.k = k

    def fit(self, history):
        if not 1 <= self.k < history.shape[1]:
            raise ValueError("k must be positive and smaller than the catalog")
        self.history = history
        norms = np.sqrt(np.asarray(history.power(2).sum(axis=0)).ravel())
        normalized = history @ sparse.diags(1 / np.maximum(norms, 1e-12))
        normalized = normalized.tocsc()
        neighbors, targets, weights = [], [], []
        # Compute similarity in blocks to avoid a dense catalog-by-catalog matrix.
        for start in range(0, history.shape[1], 256):
            stop = min(start + 256, history.shape[1])
            similarity = (normalized.T @ normalized[:, start:stop]).toarray()
            similarity[np.arange(start, stop), np.arange(stop - start)] = 0
            for offset, target in enumerate(range(start, stop)):
                values = similarity[:, offset]
                top = np.argpartition(-values, self.k - 1)[:self.k]
                top = top[values[top] > 0]
                neighbors.extend(top.tolist())
                targets.extend([target] * len(top))
                weights.extend(values[top].tolist())
        self.similarity = sparse.csr_matrix(
            (np.array(weights, dtype=np.float32), (neighbors, targets)),
            shape=(history.shape[1], history.shape[1]),
        )
        return self

    def scores(self):
        scores = (self.history @ self.similarity).toarray()
        # A zero score means no contributing neighbors. Use train popularity
        # only to rank these otherwise tied candidates, below positive KNN scores.
        popularity = np.asarray(self.history.sum(axis=0)).ravel()
        fallback = (popularity + 1) / (popularity.max() + 1)
        scores[scores == 0] = np.broadcast_to(-1 + fallback * 0.5, scores.shape)[scores == 0]
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "HW2/outputs/knn")
    parser.add_argument("--ks", type=int, nargs="+", default=[20, 50, 100, 200])
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    args = parser.parse_args()
    data = load_data(args.data_dir)
    train, valid = temporal_split(data.interactions, args.valid_ratio)
    history, truth = data.matrix(train), data.matrix(valid)
    summary = split_summary(data, train, valid)
    print(summary, flush=True)
    results = []
    for k in args.ks:
        started = time.perf_counter()
        model = ItemKNN(k).fit(history)
        metrics = evaluate(model.scores(), history, truth)
        row = {"k": k, **metrics, "seconds": time.perf_counter() - started}
        results.append(row)
        print(row, flush=True)
    best = max(results, key=lambda row: row["ndcg@20"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output_dir / "validation.csv", index=False)
    save_json(args.output_dir / "metrics.json", {
        **summary, "valid_ratio": args.valid_ratio, "best": best,
        "results": results, "public_leaderboard": None,
    })
    print(f"Refitting k={best['k']} on all train.csv interactions", flush=True)
    full = data.matrix(data.interactions)
    model = ItemKNN(best["k"]).fit(full)
    sparse.save_npz(args.output_dir / "similarity.npz", model.similarity)
    write_submission(data, model.scores(), full, args.output_dir / "submission.csv")


if __name__ == "__main__":
    main()
