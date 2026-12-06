"""Independently audit saved full-run predictions and write aggregate results."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    run = Path('runs/full_seed42')
    evaluation = Path('runs/full_seed42_test')
    config = json.loads((run/'config.json').read_text())
    history = json.loads((run/'history.json').read_text())
    metrics = json.loads((evaluation/'metrics.json').read_text())
    assert not config['limited_run'] and not metrics['evaluation_limited_run']
    assert digest(Path(config['cache'])/'manifest.json') == config['manifest_sha256']
    assert digest(run/'best.pt') == metrics['checkpoint_sha256']
    for name, sha in config['source_sha256'].items():
        assert digest(Path('factorvae')/name) == sha, name
    predictions = pd.read_parquet(evaluation/'predictions.parquet')
    index = pd.read_parquet(Path(config['cache'])/'test.parquet')
    keys = ['session_id', 'instrument']
    assert not predictions.duplicated(keys).any()
    pd.testing.assert_frame_equal(predictions[keys].sort_values(keys).reset_index(drop=True),
                                  index[keys].sort_values(keys).reset_index(drop=True))
    joined = predictions.merge(index[keys+['forward_return']], on=keys, validate='one_to_one', suffixes=('', '_source'))
    np.testing.assert_allclose(joined.forward_return, joined.forward_return_source, equal_nan=True)
    assert np.isfinite(predictions[['prediction','prediction_std']].to_numpy()).all()
    assert (predictions.prediction_std > 0).all()
    # Independent pandas ranking/correlation, rather than the training metrics helper.
    daily = predictions.groupby('session_id')[['prediction','forward_return']].apply(
        lambda f: f[['prediction','forward_return']].dropna().rank(method='average').corr().iloc[0,1])
    saved = pd.read_csv(evaluation/'daily_metrics.csv').set_index('session_id')
    np.testing.assert_allclose(daily, saved.loc[daily.index, 'rank_ic'], atol=1e-12)
    np.testing.assert_allclose(daily.mean(), metrics['rank_ic'], atol=1e-12)
    np.testing.assert_allclose(daily.mean()/daily.std(ddof=0), metrics['rank_icir'], atol=1e-12)
    yearly = {}
    for year, frame in saved.groupby(pd.to_datetime(saved.date).dt.year):
        values = frame.rank_ic
        yearly[str(year)] = {'days': len(values), 'rank_ic': float(values.mean()),
                            'rank_icir': float(values.mean()/values.std(ddof=0))}
    best = max(history, key=lambda row: row['validation']['rank_ic'])
    cpu_validation = json.loads(Path('runs/full_seed42_validation_cpu/metrics.json').read_text())
    assert cpu_validation['checkpoint_sha256'] == metrics['checkpoint_sha256']
    assert abs(cpu_validation['rank_ic'] - best['validation']['rank_ic']) < 1e-5
    assert history[-1]['epoch'] - best['epoch'] >= config['patience'] or history[-1]['epoch'] == config['epochs']
    universes = {s: int(pd.read_parquet(Path(config['cache'])/f'{s}.parquet', columns=['instrument']).instrument.nunique())
                 for s in ('train','validation','test')}
    summary = {'seed': config['seed'], 'epochs_completed': len(history), 'best_epoch': best['epoch'],
               'training_device_recorded': config['resolved_device'], 'evaluation_device': 'cpu',
               'validation_at_selection': best['validation'], 'validation_reloaded_cpu': cpu_validation,
               'test': metrics, 'test_by_year': yearly,
               'predicted_stock_days': len(predictions), 'missing_label_stock_days_retained': int(predictions.forward_return.isna().sum()),
               'unique_stocks_by_split': universes, 'independent_metric_check_passed': True,
               'source_and_cache_hashes_verified': True,
               'paper_table1': {'seeds': 5, 'rank_ic_mean': .055, 'rank_ic_std': .004, 'rank_icir_mean': .568, 'rank_icir_std': .044},
               'remaining': ['two additional seeds (three-seed partial replication)', 'matched baselines and prior-only ablation',
                             'held-out-stock experiments', 'portfolio backtesting', 'author settings and preprocessing fidelity']}
    Path('reports').mkdir(exist_ok=True)
    Path('reports/full_seed42.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
