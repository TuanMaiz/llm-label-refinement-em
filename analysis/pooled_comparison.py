"""Paired comparison pooled over seeds.

The same pairs are resampled for every seed (2,000 resamples, seed 0); in each resample the
match-F1 difference is computed per seed and averaged. 95% percentile CI; two-sided bootstrap
p = 2 x min(share of resamples with delta <= 0, share with delta >= 0). Per seed: exact McNemar
from analysis.paired_comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from analysis.paired_comparison import aligned, bootstrap_f1, load_predictions, match_f1, mcnemar_exact


def pooled(pairs: list[tuple[Path, Path]], resamples: int = 2000, seed: int = 0) -> dict:
    data = [aligned(load_predictions(l), load_predictions(r)) for l, r in pairs]
    n = len(data[0][0])
    ids = [sorted(load_predictions(l)) for l, _ in pairs]
    if any(len(d[0]) != n for d in data) or any(i != ids[0] for i in ids):
        raise ValueError('seeds cover different pairs')
    idx = np.random.default_rng(seed).integers(0, n, size=(resamples, n))
    deltas = np.mean([bootstrap_f1(y, a, idx) - bootstrap_f1(y, b, idx) for y, a, b in data], axis=0)
    per_seed = [match_f1(y, a) - match_f1(y, b) for y, a, b in data]
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    p = min(1.0, 2 * min(float((deltas <= 0).mean()), float((deltas >= 0).mean())))
    return {'delta_f1': float(np.mean(per_seed)), 'ci_low': float(lo), 'ci_high': float(hi), 'p_value': p,
            'per_seed_delta': per_seed, 'per_seed_mcnemar_p': [mcnemar_exact(y, a, b)['p_value'] for y, a, b in data],
            'pairs': n, 'seeds': len(pairs), 'resamples': resamples, 'seed': seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='folder with arm-<X>[-seed<N>] runs')
    parser.add_argument('--runs', type=json.loads, required=True,
                        help='JSON {arm: [run folder per seed, in seed order]}')
    parser.add_argument('--compare', nargs='+', required=True, help='LEFT-RIGHT, e.g. S-A A-G')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    out = []
    for split in ('validation', 'test'):
        for item in args.compare:
            left, right = item.split('-')
            pairs = [(args.root / l / f'{split}-predictions.jsonl', args.root / r / f'{split}-predictions.jsonl')
                     for l, r in zip(args.runs[left], args.runs[right], strict=True)]
            out.append({'split': split, 'left': left, 'right': right, **pooled(pairs)})
    text = json.dumps(out, indent=2) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
