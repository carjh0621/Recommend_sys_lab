"""EASE, SASRec, and ItemKNN for the rank ensemble."""

import numpy as np
import torch
from scipy import linalg, sparse
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn import functional as F


SASREC_CONFIG = {
    'length': 50, 'hidden_size': 64, 'layers': 2, 'heads': 2, 'dropout': .3,
    'learning_rate': .001, 'weight_decay': .001, 'batch_size': 64, 'epochs': 40, 'seed': 42,
}


def fit_ease(fold):
    ratings = fold.train.rating.to_numpy() / 5
    values = fold.data.matrix(fold.train, ratings).toarray().astype(np.float64)
    gram = values @ values.T
    solved = linalg.solve(gram + 100 * np.eye(len(gram)), values, assume_a='pos')
    diagonal = np.einsum('ui,ui->i', values, solved)
    return ((gram @ solved - values * diagonal) / np.maximum(1 - diagonal, 1e-10)).astype(np.float32)


def positive_neighbors(similarity, k):
    values, indices, pointers = [], [], [0]
    for start in range(0, similarity.shape[0], 256):
        for row in similarity[start:start + 256].toarray():
            neighbors = np.argsort(-row, kind='stable')[:k]
            neighbors = neighbors[row[neighbors] > 0]
            values.extend(row[neighbors])
            indices.extend(neighbors)
            pointers.append(len(values))
    return sparse.csr_matrix((np.asarray(values, dtype=np.float32), indices, pointers),
                             shape=similarity.shape)


def fit_itemknn(fold):
    ratings = fold.train.rating.to_numpy()
    stats = fold.train.groupby('u').rating.agg(['sum', 'count'])
    shrunk = (stats['sum'] + 10 * float(ratings.mean())) / (stats['count'] + 10)
    weights = np.exp(np.clip((ratings - shrunk.loc[fold.train.u].to_numpy()) / 2, -2, 2))
    values = fold.data.matrix(fold.train, weights)
    unit_columns = normalize(values, axis=0)
    similarity = (unit_columns.T @ unit_columns).tocsr()
    similarity.setdiag(0)
    similarity.eliminate_zeros()
    return (values @ positive_neighbors(similarity, 100)).toarray().astype(np.float32)


class SASRec(nn.Module):
    def __init__(self, n_items):
        super().__init__()
        config = SASREC_CONFIG
        dim = config['hidden_size']
        # Keep the original token layout and initialization for reproducibility.
        self.item = nn.Embedding(n_items + 2, dim, padding_idx=0)
        self.position = nn.Embedding(config['length'], dim)
        self.dropout = nn.Dropout(config['dropout'])
        self.norm = nn.LayerNorm(dim)
        layer = nn.TransformerEncoderLayer(
            dim, config['heads'], dim * 4, dropout=config['dropout'],
            batch_first=True, activation='gelu', norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, config['layers'], enable_nested_tensor=False)
        self.bias = nn.Parameter(torch.zeros(n_items + 2))
        nn.init.normal_(self.item.weight, std=.02)
        nn.init.normal_(self.position.weight, std=.02)
        with torch.no_grad():
            self.item.weight[0].zero_()
        self.scale = dim ** .5

    def forward(self, tokens):
        length = tokens.shape[1]
        hidden = self.norm(self.item(tokens) * self.scale + self.position(torch.arange(length))[None, :, :])
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        return self.encoder(self.dropout(hidden), mask=mask, src_key_padding_mask=tokens == 0)

    @torch.no_grad()
    def score(self, sequences):
        self.eval()
        length = SASREC_CONFIG['length']
        result = []
        for start in range(0, len(sequences), 64):
            batch = sequences[start:start + 64]
            tokens = np.zeros((len(batch), length), dtype=np.int64)
            ends = []
            for row, sequence in enumerate(batch):
                history = sequence[-length:] + 1
                tokens[row, :len(history)] = history
                ends.append(len(history) - 1)
            hidden = self(torch.from_numpy(tokens))[torch.arange(len(batch)), torch.tensor(ends)]
            result.append((hidden @ self.item.weight[1:-1].T + self.bias[1:-1]).numpy())
        return np.concatenate(result)


def sequence_windows(sequences, length):
    inputs, targets = [], []
    for sequence in sequences:
        end = len(sequence) - 1
        for start in range(0, end, length // 2):
            history = sequence[start:start + length] + 1
            following = sequence[start + 1:start + length + 1] + 1
            x, y = np.zeros(length, dtype=np.int64), np.zeros(length, dtype=np.int64)
            x[:len(following)] = history[:len(following)]
            y[:len(following)] = following
            inputs.append(x)
            targets.append(y)
            if start + length >= end:
                break
    return np.stack(inputs), np.stack(targets)


def fit_sasrec(fold, validate=None):
    config = SASREC_CONFIG
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    sequences = fold.sequences()
    inputs, targets = sequence_windows(sequences, config['length'])
    model = SASRec(fold.data.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'],
                                  weight_decay=config['weight_decay'])
    active = torch.from_numpy(np.flatnonzero(np.asarray(fold.seen.sum(axis=0)).ravel()) + 1)
    classes = np.full(fold.data.shape[1] + 2, -1, dtype=np.int64)
    classes[active.numpy()] = np.arange(len(active))
    n_batches = int(np.ceil(len(inputs) / config['batch_size']))
    best, best_scores, stale = -1., None, 0

    for epoch in range(1, config['epochs'] + 1):
        model.train()
        total_loss, observations = 0., 0
        for indices in np.array_split(rng.permutation(len(inputs)), n_batches):
            x, y = inputs[indices], targets[indices]
            selected = y > 0
            hidden = model(torch.from_numpy(x))[torch.from_numpy(selected)]
            logits = hidden @ model.item(active).T + model.bias[active]
            loss = F.cross_entropy(logits, torch.from_numpy(classes[y[selected]]))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            count = int(selected.sum())
            total_loss += float(loss.detach()) * count
            observations += count

        mean_loss = total_loss / max(observations, 1)
        print(f'SASRec epoch {epoch}/{config["epochs"]} loss={mean_loss:.5f}', flush=True)
        if validate is not None and epoch % 2 == 0:
            scores = model.score(sequences)
            ndcg = validate(scores)
            if ndcg > best + 1e-7:
                best, best_scores, stale = ndcg, scores, 0
            else:
                stale += 1
            if stale >= 5:
                break
    return best_scores if validate is not None else model.score(sequences)
