"""Score a saved checkpoint; test evaluation is a separate explicit command."""
import argparse
import json
from pathlib import Path
import torch
from .data import DailyDataset
from .prepare import sha256
from .smoke import select_device
from .train import build_model, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('data/features20'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    parser.add_argument('--max-days', type=int)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--heldout-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = select_device(args.device)
    # Only load checkpoints produced by this project from a trusted local path.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if checkpoint['run_config']['manifest_sha256'] != sha256(args.cache / 'manifest.json'):
        raise ValueError('Checkpoint and feature cache do not match')
    dataset = DailyDataset(args.cache, args.split, args.max_days)
    cohort = None
    if args.heldout_only:
        cohort = dataset.manifest['excluded_instruments']
        if args.split != 'test' or not cohort:
            raise ValueError('--heldout-only requires test split and a holdout-specific cache')
    model_kind = checkpoint['run_config'].get('model_kind', 'factorvae')
    model = build_model(model_kind, checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model_state'])
    args.output.mkdir(parents=True, exist_ok=False)
    metrics, daily = evaluate(model, dataset, device, args.output / 'predictions.parquet', cohort)
    daily.to_csv(args.output / 'daily_metrics.csv', index=False)
    report = {'model_kind': model_kind, 'split': args.split, 'checkpoint': str(args.checkpoint),
              'checkpoint_sha256': sha256(args.checkpoint),
              'training_limited_run': checkpoint['run_config']['limited_run'],
              'evaluation_limited_run': args.max_days is not None, 'heldout_only': args.heldout_only,
              **metrics}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
