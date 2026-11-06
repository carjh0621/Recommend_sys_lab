"""Q2: NeuMF (separate GMF/MLP embeddings), trained from scratch with BCE."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from common import (ROOT, evaluate, load_data, save_json, split_summary,
                    temporal_split, write_submission)


class NeuMF(nn.Module):
    """Architecture reference: He et al., Neural Collaborative Filtering (2017).

    https://github.com/hexiangnan/neural_collaborative_filtering
    Reimplemented in PyTorch, without GMF/MLP pretraining.
    """

    def __init__(self, n_users, n_items, factors=16):
        super().__init__()
        self.user_gmf = nn.Embedding(n_users, factors)
        self.item_gmf = nn.Embedding(n_items, factors)
        self.user_mlp = nn.Embedding(n_users, 32)
        self.item_mlp = nn.Embedding(n_items, 32)
        self.mlp = nn.Sequential(nn.Linear(64, 32), nn.ReLU(),
                                 nn.Linear(32, 16), nn.ReLU(),
                                 nn.Linear(16, 8), nn.ReLU())
        self.output = nn.Linear(factors + 8, 1)
        for layer in self.modules():
            if isinstance(layer, nn.Embedding):
                nn.init.normal_(layer.weight, std=0.01)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, users, items):
        gmf = self.user_gmf(users) * self.item_gmf(items)
        mlp = self.mlp(torch.cat([self.user_mlp(users), self.item_mlp(items)], dim=-1))
        return self.output(torch.cat([gmf, mlp], dim=-1)).squeeze(-1)


def initialize(shape, args):
    torch.manual_seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    model = NeuMF(*shape, factors=args.factors).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    return model, optimizer, np.random.default_rng(args.seed)


def sample_training_pairs(history, negatives, rng):
    """Negatives exclude only this fit's history, never validation targets."""
    positive_users, positive_items = history.nonzero()
    negative_users = np.repeat(positive_users, negatives)
    active_items = np.flatnonzero(history.getnnz(axis=0))
    consumed = history.toarray().astype(bool)
    if np.any(consumed.sum(axis=1) >= len(active_items)):
        raise ValueError("A user consumed every training item; cannot sample negatives")
    negative_items = rng.choice(active_items, size=len(negative_users))
    invalid = consumed[negative_users, negative_items]
    while invalid.any():
        negative_items[invalid] = rng.choice(active_items, size=int(invalid.sum()))
        invalid = consumed[negative_users, negative_items]
    users = np.concatenate([positive_users, negative_users]).astype(np.int64)
    items = np.concatenate([positive_items, negative_items]).astype(np.int64)
    labels = np.concatenate([np.ones(len(positive_users)), np.zeros(len(negative_users))]).astype(np.float32)
    order = rng.permutation(len(users))
    return users[order], items[order], labels[order]


def train_epoch(model, optimizer, history, args, rng):
    model.train()
    users, items, labels = sample_training_pairs(history, args.negatives, rng)
    total_loss = 0.0
    for start in range(0, len(users), args.batch_size):
        stop = start + args.batch_size
        user = torch.as_tensor(users[start:stop], device=args.device)
        item = torch.as_tensor(items[start:stop], device=args.device)
        label = torch.as_tensor(labels[start:stop], device=args.device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(user, item), label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(label)
    return total_loss / len(users)


@torch.no_grad()
def full_scores(model, shape, device):
    model.eval()
    n_users, n_items = shape
    scores = np.empty(shape, dtype=np.float32)
    items = torch.arange(n_items, device=device)
    # Score every item for a few users at a time; no negative sampling at eval.
    for start in range(0, n_users, 8):
        stop = min(start + 8, n_users)
        users = torch.arange(start, stop, device=device).repeat_interleave(n_items)
        candidates = items.repeat(stop - start)
        scores[start:stop] = model(users, candidates).reshape(stop - start, n_items).cpu().numpy()
    return scores


def save_model(path, model, data, args, epochs):
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "user_ids": data.user_ids.tolist(), "item_ids": data.item_ids.tolist(),
                "factors": args.factors, "epochs": epochs, "seed": args.seed}, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "HW2/outputs/neumf")
    parser.add_argument("--valid-ratio", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--factors", type=int, default=16)
    parser.add_argument("--negatives", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.00001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.factors, args.negatives, args.batch_size, args.threads) < 1:
        parser.error("Epochs, patience, factors, negatives, batch size and threads must be positive")
    torch.set_num_threads(args.threads)
    data = load_data(args.data_dir)
    train, valid = temporal_split(data.interactions, args.valid_ratio)
    history, truth = data.matrix(train), data.matrix(valid)
    summary = split_summary(data, train, valid)
    print(summary, flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, optimizer, rng = initialize(data.shape, args)
    results, best, stale = [], None, 0
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        loss = train_epoch(model, optimizer, history, args, rng)
        metrics = evaluate(full_scores(model, data.shape, args.device), history, truth)
        row = {"epoch": epoch, "loss": loss, **metrics,
               "seconds": time.perf_counter() - started}
        results.append(row)
        print(row, flush=True)
        if best is None or row["ndcg@20"] > best["ndcg@20"]:
            best, stale = row, 0
            save_model(args.output_dir / "best_validation.pt", model, data, args, epoch)
        else:
            stale += 1
        pd.DataFrame(results).to_csv(args.output_dir / "validation.csv", index=False)
        if stale >= args.patience:
            print(f"Early stopping: best validation epoch={best['epoch']}", flush=True)
            break
    save_json(args.output_dir / "metrics.json", {
        **summary, "valid_ratio": args.valid_ratio, "best": best, "results": results,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "public_leaderboard": None,
    })
    # Reinitialize and refit all rows for the selected number of epochs.
    # Never use the Kaggle leaderboard to decide when to stop this run.
    full = data.matrix(data.interactions)
    model, optimizer, rng = initialize(data.shape, args)
    print(f"Refitting all train.csv for {best['epoch']} epochs", flush=True)
    for epoch in range(1, best["epoch"] + 1):
        loss = train_epoch(model, optimizer, full, args, rng)
        print(f"Refit epoch={epoch}, loss={loss:.6f}", flush=True)
    save_model(args.output_dir / "final.pt", model, data, args, best["epoch"])
    write_submission(data, full_scores(model, data.shape, args.device), full,
                     args.output_dir / "submission.csv")


if __name__ == "__main__":
    main()
