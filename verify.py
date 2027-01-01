"""Recompute QSR-Bench statistics from the published tables, entirely offline."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
METRICS = ('ndcg10', 'mrr10', 'recall5', 'recall20')
SEED = 'QSR-Bench:BEIR:2026-12-31:v1'
EPS = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected):
    np.testing.assert_allclose(actual, np.asarray(expected, float), atol=EPS, rtol=0)


def records(name):
    with (ROOT / 'results' / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def bootstrap(rows, hardware):
    """Use the study's exact RNG stream and row order for matched draws."""
    unit = 'wave' if hardware else 'quartile'
    seed = json.dumps([SEED, 'bootstrap', unit, len(rows)], separators=(',', ':')) + '\n'
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest()[:16], 16))

    def draw(n):
        return rng.multinomial(n, [1 / n] * n, size=10000)

    if hardware:
        wave = np.array([int(r['wave']) for r in rows])
        close(np.bincount(wave, minlength=13), [0] + [15] * 12)
        weights = draw(12)[:, wave - 1]
    else:
        weights = np.zeros((10000, len(rows)), dtype=float)
        ds = np.array([r['dataset'] for r in rows])
        quartile = np.array([int(r['quartile']) for r in rows])
        for task in np.unique(ds):
            if task == 'cqadupstack':
                forums = [r['corpus'] for r in rows if r['dataset'] == task]
                groups, mapping = np.unique(forums, return_inverse=True)
                require(len(groups) == 12, 'CQADupStack forum count')
                weights[:, ds == task] = draw(12)[:, mapping]
            else:
                for q in range(1, 5):
                    mask = (ds == task) & (quartile == q)
                    require(mask.sum() == 12, 'Length stratum size')
                    weights[:, mask] = draw(12)
    close(weights.sum(1), len(rows))
    return weights / len(rows)


def study(name, n, methods):
    hardware = name == 'hardware'
    summary = records(name + '/summary')
    raw = records(name + '/per_query')
    grouped = records(name + '/by_dataset')
    labels = [r['method'] for r in summary]
    base = [r for r in raw if r['method'] == 'cosine']
    ids = [r['query_id'] for r in base]
    require(len(base) == len(set(ids)) == n and len(raw) == n * methods, name)
    require(len(labels) == len(set(labels)) == methods and len(grouped) == 15, name)
    values = {}
    for label in labels:
        rows = [r for r in raw if r['method'] == label]
        require([r['query_id'] for r in rows] == ids, label)
        values[label] = np.array([[float(r[k]) for k in METRICS] for r in rows])
    for row in grouped:
        mask = np.array([r['dataset'] == row['dataset'] for r in base])
        require(mask.sum() == int(row['n']) == n // 15, 'Unbalanced tasks')
        close([values[m][mask, 0].mean() for m in labels], [row[m] for m in labels])
    weights = bootstrap(base, hardware)
    diff = np.column_stack([values[m][:, 0] - values['cosine'][:, 0] for m in labels])
    intervals = np.percentile(weights @ diff, [2.5, 97.5], axis=0)
    for i, row in enumerate(summary):
        close(values[labels[i]].mean(0), [row[k] for k in METRICS])
        d = diff[:, i]
        close([d.mean(), *intervals[:, i]], [row[k] for k in ('delta_ndcg10', 'low95', 'high95')])
        close([(d > EPS).sum(), (abs(d) <= EPS).sum(), (d < -EPS).sum()],
              [row[k] for k in ('better', 'unchanged', 'worse')])
    print(f'{name}: {n} queries, {methods} methods, all summary statistics verified')
    if hardware:
        for ref in ['cosine', 'pca8_exact', 'pca8_mc512']:
            delta = values['qpu'][:, 0] - values[ref][:, 0]
            lo, hi = np.percentile(weights @ delta, [2.5, 97.5])
            print(f'QPU minus {ref}: {delta.mean():+.5f} [{lo:+.5f}, {hi:+.5f}]')
    return {r['query_id']: int(r['wave']) for r in base if int(r['wave'])}


def compare(left, right):
    i, j = np.triu_indices(20, 1)
    change = (left[:, i] - left[:, j]) * (right[:, i] - right[:, j])
    return np.stack([(change > 0).sum(1), (change < 0).sum(1), (change == 0).sum(1)], 1)


def hardware_counts(waves):
    pairs = records('hardware/pairs')
    require(len(pairs) == 3600, 'Circuit count')
    require(len({(r['query_id'], r['cosine_rank']) for r in pairs}) == 3600, 'Duplicate')
    require(all(waves[r['query_id']] == int(r['wave']) for r in pairs), 'Incorrect wave')
    require([r['query_id'] for r in pairs] == [q for q in waves for _ in range(20)], 'Pair order')

    def column(name):
        return np.array([float(r[name]) for r in pairs]).reshape(-1, 20)

    zeros = column('zeros')
    close(zeros / 512, column('qpu'))
    close(zeros.sum(), 708600)
    for name in ['cosine', 'ideal', 'simulated', 'qpu']:
        rank = np.argsort(np.argsort(-column(name), kind='stable'), kind='stable') + 1
        close(rank, column(name + '_rank'))
    for method in ['simulated', 'qpu']:
        counts = compare(column('ideal'), column(method))
        error = (column('ideal') - column(method)) ** 2
        print(f'{method}: RMSE {np.sqrt(error.mean()):.5f}, reversals {counts[:, 1].sum()}/34200')
    runs = records('hardware/waves')
    require(len(runs) == 12, 'Batch count')
    for row in runs:
        mask = column('wave')[:, 0] == int(row['wave'])
        close([zeros[mask].sum(), *counts[mask, 1:].sum(0), np.sqrt(error[mask].mean())],
              [row[k] for k in ('zero_count', 'reversed', 'ties', 'rmse')])
    first = [r for r in pairs if r['wave'] == '1']
    repeat = records('retest/counts')
    keys = lambda rows: [(r['query_id'], r['cosine_rank']) for r in rows]
    require(keys(first) == keys(repeat) and len(repeat) == 300, 'Repeat alignment')
    samples = {x: np.array([int(r[x]) for r in repeat]).reshape(15, 20) / 256 for x in 'ABC'}
    close((samples['A'] + samples['B']) / 2, column('qpu')[column('wave')[:, 0] == 1])
    for a, b in ('AB', 'AC', 'BC'):
        rows = [r for r in records('retest/per_query') if r['comparison'] == a + b]
        require([r['query_id'] for r in rows] == [r['query_id'] for r in first[::20]], 'Repeat IDs')
        close(compare(samples[a], samples[b]), [[r[k] for k in ('same', 'reversed', 'tied')] for r in rows])
        close(np.sqrt(np.mean((samples[a] - samples[b]) ** 2, axis=1)), [r['rmse'] for r in rows])
    print('3,600 primary pairs and 300 repeat pairs verified')


if __name__ == '__main__':
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        expected, filename = line.split('  ', 1)
        require(hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected, filename)
    subset = study('offline', 720, 43)
    device = study('hardware', 180, 11)
    require(subset == device, 'Hardware subset mismatch')
    hardware_counts(device)
