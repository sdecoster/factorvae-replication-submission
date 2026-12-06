"""Verify the reported headlines or retrain the full FactorVAE from market data."""

import argparse
import csv
from hashlib import file_digest
import json
from math import isclose, sqrt
from pathlib import Path
import shutil
from statistics import mean, pstdev, stdev
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'stocks': 'https://github.com/chenditc/investment_data/releases/download/2026-12-01/qlib_bin.tar.gz',
    'index': 'https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_cn_1d_v3.zip',
}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(actual, expected, label):
    if not isclose(actual, expected, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f'{label} differs: {actual} versus {expected}')


def verify():
    reports = ROOT / 'reports'
    for seed in (42, 0):
        directory = reports / 'full_model' / f'full_seed{seed}_test'
        with (directory / 'daily_metrics.csv').open(newline='') as stream:
            values = [float(row['rank_ic']) for row in csv.DictReader(stream) if row['rank_ic']]
        metrics = load_json(directory / 'metrics.json')
        rank_ic = mean(values)
        icir = rank_ic / pstdev(values)
        check(len(values), 487, 'Test days')
        check(rank_ic, metrics['rank_ic'], 'Rank IC')
        check(icir, metrics['rank_icir'], 'Rank ICIR')
        print(f'Table 1 analogue, seed {seed}: Rank IC {rank_ic:.6f}, Rank ICIR {icir:.6f}')

        portfolio = reports / 'backtest' / f'seed{seed}'
        with (portfolio / 'daily_topk-drop_prediction.csv').open(newline='') as stream:
            excess = [float(row['excess_with_cost']) for row in csv.DictReader(stream)]
        ar = mean(excess) * 238
        ir = mean(excess) / stdev(excess) * sqrt(238)
        cumulative, peak, max_drawdown = 0.0, None, 0.0
        for daily in excess:
            cumulative += daily
            peak = cumulative if peak is None else max(peak, cumulative)
            max_drawdown = min(max_drawdown, cumulative - peak)
        metrics = load_json(portfolio / 'metrics.json')['variants']['TopK-Drop (prediction)']
        recorded = metrics['table3_qlib_convention']['excess_return_with_cost']
        for key, value in [('days', len(excess)), ('annualized_return', ar),
                           ('information_ratio', ir), ('max_drawdown', max_drawdown)]:
            check(value, recorded[key], key)
        print(f'Table 3 analogue, seed {seed}: AR {ar:+.2%}, IR {ir:.2f}, MDD {max_drawdown:.2%}')


def run(*arguments):
    subprocess.run([sys.executable, *(str(arg) for arg in arguments)], cwd=ROOT, check=True)


def fetch_data(destination):
    from rebuild_market_data import ARCHIVE_HASHES

    downloads = destination.parent / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    archives = {}
    for source, url in SOURCES.items():
        path = downloads / url.rsplit('/', 1)[-1]
        if not path.exists():
            part = path.with_suffix(path.suffix + '.part')
            print(f'Downloading {path.name}', flush=True)
            with urlopen(url, timeout=120) as response, part.open('wb') as output:
                shutil.copyfileobj(response, output)
            with part.open('rb') as downloaded:
                if file_digest(downloaded, 'sha256').hexdigest() != ARCHIVE_HASHES[source]:
                    raise ValueError(f'Unexpected checksum for {path.name}')
            part.replace(path)
        archives[source] = path
    run('scripts/rebuild_market_data.py', '--stocks', archives['stocks'],
        '--index', archives['index'], '--output', destination)


def retrain(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cache = output / 'features20'
    if args.fetch:
        data = output / 'market_data'
        fetch_data(data)
    elif args.data:
        data = args.data.resolve()
    else:
        data = output / 'factorvae_data'
    preparation = ['-m', 'factorvae.prepare', '--data', data, '--output', cache]
    if args.archive:
        preparation.extend(('--archive', args.archive.resolve()))
    run(*preparation)

    for seed in args.seeds:
        training = output / f'full_seed{seed}'
        results = output / f'full_seed{seed}_test'
        run('-u', '-m', 'factorvae.train', '--cache', cache, '--output', training,
            '--model-kind', 'factorvae', '--device', args.device, '--seed', seed)
        run('-u', '-m', 'factorvae.evaluate', '--cache', cache, '--split', 'test',
            '--checkpoint', training / 'best.pt', '--output', results, '--device', 'cpu')
        if args.backtest:
            run('scripts/run_backtest.py', '--data', data, '--output', output / f'backtest_seed{seed}',
                '--predictions', results / 'predictions.parquet', '--eta', '0.02', '0.1', '0.5', '1')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode')
    modes.add_parser('verify', help='Recalculate published headlines from the committed daily series')
    training = modes.add_parser('train', help='Fit FactorVAE and calculate the headlines from raw inputs')
    source = training.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path, help='Use the original team data handoff ZIP')
    source.add_argument('--data', type=Path, help='Use an existing prepared market-data directory')
    source.add_argument('--fetch', action='store_true', help='Download and rebuild the pinned market data')
    training.add_argument('--seeds', nargs='+', type=int, default=[42], choices=[42, 0])
    training.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    training.add_argument('--output', type=Path, default=Path('runs/reproduction'))
    training.add_argument('--backtest', action='store_true', help='Also regenerate the portfolio result')
    args = parser.parse_args()
    if args.mode == 'train':
        retrain(args)
    else:
        verify()


if __name__ == '__main__':
    main()
