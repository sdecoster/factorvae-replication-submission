"""Train whole daily cross-sections and select checkpoints on validation Rank IC."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from .data import DailyDataset
from .gru import GRUBaseline, GRUConfig
from .metrics import rank_ic, summarize
from .model import FactorVAE, FactorVAEConfig
from .prepare import sha256
from .prior import FactorVAEPrior
from .smoke import select_device


MODEL_TYPES = {
    'factorvae': (FactorVAE, FactorVAEConfig),
    'gru': (GRUBaseline, GRUConfig),
    'prior': (FactorVAEPrior, FactorVAEConfig),
}


def build_model(kind, settings):
    model_type, config_type = MODEL_TYPES[kind]
    return model_type(config_type(**settings))


def rank_training_returns(returns):
    # Qlib CSRankNorm applied only to observed returns within a training day.
    observed = torch.isfinite(returns)
    ranks = rankdata(returns[observed].numpy(), method='average')
    targets = torch.full_like(returns, float('nan'))
    targets[observed] = torch.as_tensor((ranks / len(ranks) - 0.5) * 3.46, dtype=returns.dtype)
    return targets


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def evaluate(model, dataset, device, prediction_path=None, score_instruments=None):
    model.eval()
    daily, predictions = [], []
    for i in range(len(dataset)):
        x, y, frame = dataset[i]
        prediction = model(x.to(device))
        if isinstance(prediction, torch.Tensor):
            mean, std = prediction.cpu().numpy(), None
        else:
            mean = prediction.loc.cpu().numpy()
            std = prediction.scale.cpu().numpy()
        if not np.isfinite(mean).all() or (std is not None and not np.isfinite(std).all()):
            raise FloatingPointError('Non-finite predictions')
        labels = y.numpy()
        score = np.ones(len(frame), dtype=bool) if score_instruments is None else frame.instrument.isin(score_instruments).to_numpy()
        ic = rank_ic(mean[score], labels[score])
        daily.append({'session_id': int(frame.session_id.iloc[0]), 'date': str(frame.date.iloc[0]),
                      'rank_ic': ic, 'stocks': len(frame), 'scored_stocks': int((score & np.isfinite(labels)).sum())})
        if prediction_path:
            result = frame[['instrument', 'session_id', 'date', 'forward_return']].copy()
            result['prediction'] = mean
            if std is not None:
                result['prediction_std'] = std
            predictions.append(result)
    metrics = summarize([row['rank_ic'] for row in daily])
    if prediction_path:
        pd.concat(predictions, ignore_index=True).to_parquet(prediction_path, index=False)
    return metrics, pd.DataFrame(daily)


def run(args):
    if args.epochs < 1 or args.patience < 1 or args.threads < 1:
        raise ValueError('epochs, patience and threads must be positive')
    seed_everything(args.seed)
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    train = DailyDataset(args.cache, 'train', args.max_train_days)
    validation = DailyDataset(args.cache, 'validation', args.max_validation_days)
    model_settings = {'hidden_size': args.hidden_size}
    if args.model_kind != 'gru':
        model_settings.update(num_factors=args.factors, num_portfolios=args.portfolios,
                              kl_weight=args.kl_weight)
    model = build_model(args.model_kind, model_settings).to(device)
    config = model.config
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    run_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'resume'}
    run_config.update({'resolved_device': str(device), 'model': asdict(config),
                       'torch_version': torch.__version__, 'numpy_version': np.__version__,
                       'manifest_sha256': sha256(args.cache / 'manifest.json'),
                       'train_days': len(train), 'validation_days': len(validation),
                       'limited_run': args.max_train_days is not None or args.max_validation_days is not None,
                       'target': 'within-day percentile rank of t+1 to t+2 close return, centered and scaled by 3.46',
                       'source_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')}})
    best, stale, history = -float('inf'), 0, []
    elapsed = 0.0
    progress_path = args.output / 'progress.pt'
    if args.resume:
        progress = torch.load(progress_path, map_location='cpu', weights_only=False)
        if progress['run_config'] != run_config:
            raise ValueError('Resume requires the same configuration, cache, versions and device type')
        model.load_state_dict(progress['model_state'])
        optimizer.load_state_dict(progress['optimizer_state'])
        best, stale, history = progress['best'], progress['stale'], progress['history']
        elapsed = history[-1]['elapsed_seconds']
        print(f'Resuming after epoch {len(history)}', flush=True)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(run_config, indent=2))
    print(f'Training on {device}: {len(train)} train days, {len(validation)} validation days', flush=True)
    started = time.time()
    for epoch in range(len(history), args.epochs):
        if stale >= args.patience:
            break
        model.train()
        totals = {}
        steps = 0
        # Shuffle days, never stocks into separate market mini-batches.
        for i in np.random.default_rng(args.seed + epoch).permutation(len(train)):
            x, y, _ = train[int(i)]
            if not torch.isfinite(y).any():
                continue
            y = rank_training_returns(y)
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(x.to(device), y.to(device))
            if not torch.isfinite(losses['loss']):
                raise FloatingPointError('Non-finite training loss')
            losses['loss'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.item()
            if steps % 100 == 0:
                print(f'epoch={epoch+1} days={steps}/{len(train)} loss={totals["loss"]/steps:.6f}', flush=True)
        if not steps:
            raise ValueError('No training day has observed labels')
        metrics, daily = evaluate(model, validation, device)
        score = metrics['rank_ic']
        if score is None:
            raise ValueError('Validation Rank IC is undefined on every day')
        record = {'epoch': epoch + 1, **{k: v / steps for k, v in totals.items()},
                  'validation': metrics, 'elapsed_seconds': elapsed + time.time() - started}
        history.append(record)
        print(json.dumps(record), flush=True)
        if score > best:
            best, stale = score, 0
            payload = {'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                       'model_config': asdict(config), 'run_config': run_config, 'epoch': epoch + 1,
                       'validation': metrics, 'scaler': json.loads((args.cache / 'scaler.json').read_text()),
                       'feature_names': train.manifest['features']}
            save_checkpoint(args.output / 'best.pt', payload)
            daily.to_csv(args.output / 'best_validation_daily.csv', index=False)
        else:
            stale += 1
        if args.save_progress:
            save_checkpoint(progress_path, {'run_config': run_config, 'history': history,
                                             'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
                                             'best': best, 'stale': stale})
        (args.output / 'history.json').write_text(json.dumps(history, indent=2))
    print(f'Best validation Rank IC={best:.6f}; checkpoint: {args.output / "best.pt"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/features20'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-kind', choices=MODEL_TYPES, default='factorvae')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--hidden-size', type=int, default=64)
    parser.add_argument('--factors', type=int, default=10)
    parser.add_argument('--portfolios', type=int, default=20)
    parser.add_argument('--kl-weight', type=float, default=1.0)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--max-train-days', type=int)
    parser.add_argument('--max-validation-days', type=int)
    parser.add_argument('--save-progress', action='store_true', help='Save training state at each completed epoch')
    parser.add_argument('--resume', action='store_true', help='Resume a run with an epoch progress checkpoint')
    args = parser.parse_args()
    if args.resume:
        args.save_progress = True
    run(args)


if __name__ == '__main__':
    main()
