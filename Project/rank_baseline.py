"""Train and evaluate the EASE + SASRec + ItemKNN rank ensemble."""

import argparse
import fcntl
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits

from rank_models import SASREC_CONFIG, fit_ease, fit_itemknn, fit_sasrec


PROJECT = Path(__file__).resolve().parent
OUTPUT = PROJECT / 'outputs' / 'exploratory_rank'
CSV_SHA256 = '9b7ddc2cbf5d65818cbd61ce5c31cf2ee07e9f3d904174ff5f4003f896b3878e'
RANK_WEIGHTS = (.6096774193548387, .3, .09032258064516129)


@dataclass
class Dataset:
    rows: pd.DataFrame
    users: np.ndarray
    items: np.ndarray
    targets: np.ndarray
    hashes: dict

    @classmethod
    def load(cls, root):
        root = Path(root)
        d = pd.read_csv(root / 'train.csv')
        test = pd.read_csv(root / 'test.csv')
        sample = pd.read_csv(root / 'sample_submission.csv')
        required = ['userId', 'movieId', 'rating', 'time_idx']
        if list(d.columns) != required or d.isna().any().any():
            raise ValueError('Unexpected train schema or missing values')
        if d.duplicated(['userId', 'movieId']).any() or d.duplicated(['userId', 'time_idx']).any():
            raise ValueError('Duplicate interactions or sequence indices; explicit resolution required')
        for c in ['userId', 'movieId', 'time_idx']:
            if not np.equal(d[c], np.floor(d[c])).all():
                raise ValueError(f'Non-integer {c}')
        if not np.isfinite(d.rating).all() or not d.rating.between(.5, 5).all():
            raise ValueError('Invalid rating')
        if list(test.columns) != ['id', 'userId'] or list(sample.columns) != ['id', 'recommendations']:
            raise ValueError('Unexpected test/submission schema')
        if not sample.id.equals(test.id) or test.id.duplicated().any() or test.isna().any().any():
            raise ValueError('Invalid target IDs/order')
        users, items = np.sort(d.userId.unique()), np.sort(d.movieId.unique())
        if not test.userId.isin(users).all():
            raise ValueError('Unknown target user')
        d['u'] = np.searchsorted(users, d.userId)
        d['i'] = np.searchsorted(items, d.movieId)
        d['row_id'] = np.arange(len(d))
        d = d.sort_values(['u', 'time_idx']).reset_index(drop=True)
        for _, g in d.groupby('u', sort=False):
            if not np.array_equal(g.time_idx, np.arange(len(g))):
                raise ValueError('Noncontiguous sequence indices')
        hashes = {n: hashlib.sha256((root / n).read_bytes()).hexdigest()
                  for n in ['train.csv', 'test.csv', 'sample_submission.csv']}
        return cls(d, users, items, np.searchsorted(users, test.userId), hashes)

    @property
    def shape(self):
        return len(self.users), len(self.items)

    def matrix(self, rows, values=None):
        values = np.ones(len(rows), dtype=np.float32) if values is None else np.asarray(values, dtype=np.float32)
        return sparse.csr_matrix((values, (rows.u, rows.i)), shape=self.shape)


@dataclass
class Fold:
    data: Dataset
    name: str
    train: pd.DataFrame
    valid: pd.DataFrame

    @classmethod
    def create(cls, data, name):
        rng = np.random.default_rng(42)
        training, held_out = [], []
        for _, group in data.rows.groupby('u', sort=False):
            rows = group.index.to_numpy()
            length = len(rows)
            count = max(1, int(np.ceil(.1 * length)))
            if name == 'random':
                rows = rng.permutation(rows)
            end = max(3, int(np.floor(.8 * length))) if name == 'rolling' else length
            training.extend(rows[:end - count])
            held_out.extend(rows[end - count:end])
        train = data.rows.loc[training].sort_values(['u', 'time_idx']).copy()
        valid = data.rows.loc[held_out].sort_values(['u', 'time_idx']).copy()
        return cls(data, name, train, valid)

    @property
    def seen(self):
        return self.data.matrix(self.train)

    def sequences(self):
        groups = self.train.groupby('u', sort=False)
        return [groups.get_group(u).sort_values('time_idx').i.to_numpy()
                for u in range(self.data.shape[0])]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    payload=json.dumps(obj, indent=2, ensure_ascii=False, default=convert) + '\n'
    # A killed experiment must not leave a partially written result JSON.
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                                      prefix='.'+path.name,suffix='.tmp',delete=False) as handle:
        handle.write(payload)
        temporary=Path(handle.name)
    temporary.replace(path)


def cached(folder, shape, run):
    path = folder / 'scores.npy'
    if path.is_file():
        score = np.load(path, allow_pickle=False)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        score = run(folder)
    if score.shape != shape or not np.isfinite(score).all():
        raise ValueError(f'Invalid score matrix: {path}')
    if not path.is_file():
        temporary = path.with_suffix('.tmp.npy')
        np.save(temporary, score)
        temporary.replace(path)
    return score


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Ranker:
    def __init__(self, fold):
        self.fold = fold
        seen = fold.seen.toarray().astype(bool)
        self.length = seen.sum(axis=1)
        self.allowed = seen.any(axis=0)[None, :] & ~seen
        if (self.allowed.sum(axis=1) < 20).any():
            raise ValueError('Fewer than 20 eligible items for a user.')

    def ranking(self, scores, k):
        if scores.shape != self.allowed.shape or not np.isfinite(scores).all():
            raise ValueError('Invalid score matrix.')
        return np.argsort(-np.where(self.allowed, scores, -np.inf), axis=1, kind='stable')[:, :k]

    def rank_scores(self, scores):
        order = self.ranking(scores, self.allowed.shape[1])
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(1, scores.shape[1] + 1)[None, :], axis=1)
        return np.where(self.allowed, 1. / (60. + ranks.astype(np.float32)), 0.)

    def combine(self, components):
        weights = np.broadcast_to(np.asarray(RANK_WEIGHTS, dtype=np.float32), (len(self.length), 3)).copy()
        weights[:, 2] *= np.where(self.length < 50, .5, 1.5)
        weights /= weights.sum(axis=1, keepdims=True)
        return sum(self.rank_scores(scores) * weights[:, j, None] for j, scores in enumerate(components))

    def ndcg20(self, scores):
        targets = self.fold.data.targets
        held_out = self.fold.data.matrix(self.fold.valid).toarray().astype(bool)[targets]
        rank = self.ranking(scores, 20)[targets]
        discount = 1. / np.log2(np.arange(2, 22))
        count = held_out.sum(axis=1)
        gain = np.take_along_axis(held_out, rank, axis=1) @ discount
        ideal = np.r_[0., discount.cumsum()][count.clip(max=20)]
        return float((gain[ideal > 0] / ideal[ideal > 0]).mean())


def export(ranker, scores, output):
    dataset = ranker.fold.data
    users = dataset.targets
    ranking = ranker.ranking(scores, 20)[users]
    if not np.take_along_axis(ranker.allowed[users], ranking, axis=1).all():
        raise ValueError('An ineligible movie appears in the output.')
    if (np.diff(np.sort(ranking, axis=1), axis=1) == 0).any():
        raise ValueError('Duplicate movies appear in a recommendation list.')

    movies = dataset.items[ranking]
    test = pd.read_csv(PROJECT.parent / 'test.csv')
    frame = pd.DataFrame({'id': test.id, 'recommendations': [
        ' '.join(map(str, row)) for row in movies
    ]})
    temporary = output / '.rank_submission.tmp'
    frame.to_csv(temporary, index=False)
    digest = sha256(temporary)
    exact = digest == CSV_SHA256
    name = 'submission_exploratory_rank.csv' if exact else 'submission_exploratory_rank_rebuilt.csv'
    temporary.replace(output / name)
    return {'csv': name, 'sha256': digest, 'historical_sha256': CSV_SHA256,
            'exact_historical_csv': exact, 'users': len(movies), 'items_per_user': movies.shape[1],
            'unique_recommended_items': int(np.unique(movies).size)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', default='full', choices=('full', 'temporal', 'rolling', 'random'))
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    dataset = Dataset.load(PROJECT.parent)
    folder = args.output_dir / 'cache' / args.split
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('a') as lock, threadpool_limits(limits=2):
        fcntl.flock(lock, fcntl.LOCK_EX)
        fold = (Fold(dataset, 'full', dataset.rows, dataset.rows.iloc[:0]) if args.split == 'full'
                else Fold.create(dataset, args.split))
        ranker = Ranker(fold)
        signature = {
            'data': dataset.hashes, 'split': args.split, 'sasrec': SASREC_CONFIG,
            'torch': str(torch.__version__), 'numpy': np.__version__,
            'code': {name: sha256(PROJECT / name) for name in ('rank_baseline.py', 'rank_models.py')},
        }
        manifest = folder / 'config.json'
        if manifest.exists() and json.loads(manifest.read_text()) != signature:
            raise ValueError(f'Existing model scores use a different configuration. Choose another --output-dir: {folder}')
        save_json(manifest, signature)
        ease = cached(folder / 'ease', dataset.shape, lambda _: fit_ease(fold))
        itemknn = cached(folder / 'itemknn', dataset.shape, lambda _: fit_itemknn(fold))
        validate = ranker.ndcg20 if args.split == 'temporal' else None
        sasrec = cached(folder / 'sasrec', dataset.shape, lambda _: fit_sasrec(fold, validate))
        scores = ranker.combine((ease, sasrec, itemknn))
        if args.split == 'full':
            result = export(ranker, scores, args.output_dir)
            save_json(args.output_dir / 'rebuild_result.json', result)
        else:
            result = {'split': args.split, 'ndcg20': ranker.ndcg20(scores)}
            save_json(args.output_dir / f'rebuild_{args.split}.json', result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
