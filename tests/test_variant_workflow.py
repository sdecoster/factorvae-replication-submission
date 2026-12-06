import json
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from factorvae import evaluate, train
from factorvae.features import FEATURE_VERSION


@pytest.mark.parametrize('kind', ['gru', 'prior', 'factorvae', 'sfm'])
def test_train_and_score_checkpoint(tmp_path, monkeypatch, kind):
    cache = tmp_path / 'cache'
    cache.mkdir()
    features = np.random.default_rng(42).normal(size=(4, 24, 20)).astype(np.float32)
    np.save(cache / 'features.npy', features)
    (cache / 'manifest.json').write_text(json.dumps({
        'feature_version': FEATURE_VERSION,
        'features': [f'feature_{i}' for i in range(20)],
    }))
    (cache / 'scaler.json').write_text('{}')
    for split, day in [('train', 20), ('validation', 21), ('test', 22)]:
        pd.DataFrame({
            'instrument': ['A', 'B', 'C', 'D'],
            'stock_id': range(4),
            'session_id': day,
            'date': pd.Timestamp('2018-01-01') + pd.Timedelta(days=day),
            'forward_return': [.02, -.01, np.nan, .01],
        }).to_parquet(cache / f'{split}.parquet')

    run = tmp_path / 'run'
    train_command = ['train', '--model-kind', kind, '--cache', str(cache),
                     '--output', str(run), '--device', 'cpu']
    if kind == 'prior':
        train_command += ['--epochs', '2', '--save-progress']
        evaluate_epoch = train.evaluate

        def interrupt_second_epoch(*args, **kwargs):
            if (run / 'progress.pt').exists():
                raise RuntimeError('simulated runtime interruption')
            return evaluate_epoch(*args, **kwargs)

        with monkeypatch.context() as interrupted:
            interrupted.setattr(train, 'evaluate', interrupt_second_epoch)
            interrupted.setattr(sys, 'argv', train_command)
            with pytest.raises(RuntimeError, match='simulated runtime interruption'):
                train.main()
        monkeypatch.setattr(sys, 'argv', train_command + ['--resume'])
        train.main()
        history = json.loads((run / 'history.json').read_text())
        assert [record['epoch'] for record in history] == [1, 2]
    else:
        monkeypatch.setattr(sys, 'argv', train_command + ['--epochs', '1'])
        train.main()
    checkpoint = run / 'best.pt'
    if kind == 'factorvae':
        # Existing checkpoints predate model selection.
        payload = torch.load(checkpoint, weights_only=False)
        del payload['run_config']['model_kind']
        torch.save(payload, checkpoint)

    result = tmp_path / 'result'
    monkeypatch.setattr(sys, 'argv', ['evaluate', '--cache', str(cache), '--output', str(result),
                                    '--checkpoint', str(checkpoint), '--device', 'cpu', '--split', 'test'])
    evaluate.main()
    metrics = json.loads((result / 'metrics.json').read_text())
    assert metrics['model_kind'] == kind
    assert metrics['scored_days'] == 1
    predictions = pd.read_parquet(result / 'predictions.parquet')
    assert len(predictions) == 4
    assert np.isfinite(predictions.prediction).all()
    assert predictions.forward_return.isna().sum() == 1
    if kind in ('gru', 'sfm'):
        assert 'prediction_std' not in predictions
    else:
        assert (predictions.prediction_std > 0).all()
