import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('seed_runner', Path(__file__).parents[1]/'scripts/run_remaining_seeds.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    config = dict(manifest_sha256='cache', model={}, epochs=30, patience=5,
                  lr=.0002, grad_clip=1, threads=2, source_sha256={})
    for seed, score in [(42, .03), (0, .04), (1, .05)]:
        run = tmp_path/f'runs/full_seed{seed}'
        run.mkdir(parents=True)
        (run/'best.pt').write_bytes(b'fixture checkpoint')
        (run/'config.json').write_text(json.dumps(dict(config, seed=seed, limited_run=False, resolved_device='mps')))
        evaluation = tmp_path/f'runs/full_seed{seed}_test'
        evaluation.mkdir()
        metrics = dict(evaluation_limited_run=False, training_limited_run=False,
                       split='test', heldout_only=False, checkpoint_sha256=runner.digest(run/'best.pt'),
                       rank_ic=score, rank_icir=score*10, scored_days=487)
        (evaluation/'metrics.json').write_text(json.dumps(metrics))
    return config


def test_three_seed_aggregation(experiment):
    result = json.loads(runner.aggregate(experiment).read_text())
    assert [row['seed'] for row in result['runs']] == [42, 0, 1]
    assert result['rank_ic']['mean'] == pytest.approx(.04)
    assert result['rank_ic']['sample_std'] == pytest.approx(.01)
    with pytest.raises(FileExistsError):
        runner.aggregate(experiment)


def test_rejects_partial_training(experiment):
    path = runner.ROOT/'runs/full_seed1/config.json'
    config = json.loads(path.read_text())
    config['limited_run'] = True
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match='Inconsistent'):
        runner.aggregate(experiment)
