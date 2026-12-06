"""Sequential frozen-config seed runs; logs, durable status, and final aggregation.

Run from the repository root. Existing outputs are rejected to avoid overwriting
or mistaking incomplete runs for completed experiments.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [0, 1]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def commands(config, seed, device):
    output = f'runs/full_seed{seed}'
    train = [sys.executable, '-u', '-m', 'factorvae.train', '--cache', config['cache'],
             '--output', output, '--seed', str(seed), '--device', device]
    for key in ('epochs', 'patience', 'lr', 'hidden_size', 'factors', 'portfolios',
                'kl_weight', 'grad_clip', 'threads'):
        train += ['--' + key.replace('_', '-'), str(config[key])]
    evaluate = [sys.executable, '-u', '-m', 'factorvae.evaluate', '--cache', config['cache'],
                '--checkpoint', output + '/best.pt', '--output', output + '_test',
                '--split', 'test', '--device', 'cpu', '--threads', str(config['threads'])]
    return train, evaluate


def aggregate(config):
    import numpy as np
    rows = []
    for seed in [42] + SEEDS:
        run = ROOT / f'runs/full_seed{seed}'
        c = json.loads((run / 'config.json').read_text())
        metrics = json.loads((ROOT / f'runs/full_seed{seed}_test/metrics.json').read_text())
        if (c['manifest_sha256'] != config['manifest_sha256'] or c['limited_run']
                or c['seed'] != seed or metrics['evaluation_limited_run']
                or metrics['training_limited_run'] or metrics['split'] != 'test'
                or metrics['heldout_only']):
            raise ValueError('Inconsistent experiment configuration')
        if not all(np.isfinite(metrics[key]) for key in ('rank_ic', 'rank_icir')):
            raise ValueError(f'Nonfinite metrics for seed {seed}')
        for key in ('model', 'epochs', 'patience', 'lr', 'grad_clip', 'threads', 'source_sha256'):
            if c[key] != config[key]:
                raise ValueError(f'Seed {seed} differs on {key}')
        if digest(run / 'best.pt') != metrics['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed for seed {seed}')
        rows.append({'seed': seed, 'rank_ic': metrics['rank_ic'], 'rank_icir': metrics['rank_icir'],
                     'scored_days': metrics['scored_days'], 'training_device': c['resolved_device']})
    summary = {'runs': rows, 'completed_at': stamp(),
               'std_definition': 'population standard deviation across three seeds (ddof=0)',
               'evaluation_note': 'all three test evaluations use CPU; training uses the recorded device',
               'replication_scope': 'FactorVAE prediction results only; not baselines or portfolio experiments'}
    for metric in ('rank_ic', 'rank_icir'):
        values = [row[metric] for row in rows]
        summary[metric] = {'mean': float(np.mean(values)), 'std': float(np.std(values, ddof=0)),
                           'sample_std': float(np.std(values, ddof=1))}
    report = ROOT / 'reports/three_seed_results.json'
    if report.exists():
        raise FileExistsError(report)
    report.parent.mkdir(exist_ok=True)
    write_json(report, summary)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['mps', 'cpu', 'cuda'], default='mps')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    config = json.loads((ROOT / 'runs/full_seed42/config.json').read_text())
    if config['limited_run']:
        raise ValueError('Reference must be a full run')
    if digest(ROOT / config['cache'] / 'manifest.json') != config['manifest_sha256']:
        raise ValueError('Cache changed since reference run')
    for name, expected in config['source_sha256'].items():
        if digest(ROOT / 'factorvae' / name) != expected:
            raise ValueError(f'Source changed since reference run: {name}')
    if args.aggregate_only:
        print(aggregate(config))
        return
    for seed in SEEDS:
        for suffix in ('', '_test'):
            if (ROOT / f'runs/full_seed{seed}{suffix}').exists():
                raise FileExistsError(f'Existing output for seed {seed}{suffix}; inspect before restarting')
    if args.dry_run:
        for seed in SEEDS:
            for command in commands(config, seed, args.device):
                print(' '.join(command))
        return
    job = ROOT / 'runs/remaining_two_seeds'
    job.mkdir(exist_ok=False)
    status = {'state': 'running', 'started_at': stamp(), 'device': args.device,
              'seeds': SEEDS, 'completed': [], 'current_seed': None, 'stage': None,
              'reference_manifest_sha256': config['manifest_sha256']}
    write_json(job / 'status.json', status)
    try:
        for seed in SEEDS:
            status['current_seed'] = seed
            for stage, command in zip(('training', 'test_evaluation'), commands(config, seed, args.device)):
                status.update(stage=stage, updated_at=stamp())
                write_json(job / 'status.json', status)
                print(f'{stamp()} seed={seed} stage={stage}', flush=True)
                with (job / f'seed{seed}_{stage}.log').open('x') as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            status['completed'].append(seed)
            write_json(job / 'status.json', status)
        report = aggregate(config)
        status.update(state='complete', stage='complete', completed_at=stamp(), report=str(report.relative_to(ROOT)))
    except BaseException as exc:
        status.update(state='failed', error=str(exc), updated_at=stamp())
        traceback.print_exc()
        raise
    finally:
        write_json(job / 'status.json', status)


if __name__ == '__main__':
    main()
