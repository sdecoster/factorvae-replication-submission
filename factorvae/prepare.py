"""Build a versioned disk-backed feature cache from the supplied data handoff."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import pandas as pd
from .features import FEATURE_NAMES, FEATURE_VERSION, selected_alpha158, robust_parameters, normalize


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def extract_archive(archive, output):
    output = Path(output).resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            target = (output / name).resolve()
            if not target.is_relative_to(output):
                raise ValueError(f'Unsafe archive member: {name}')
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, target.open('wb') as dst:
                    shutil.copyfileobj(src, dst)


def build_cache(source, output, holdout_size=0):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    sessions = pd.read_parquet(source / 'sessions.parquet')
    ids = sessions.session_id.to_numpy()
    if not np.array_equal(ids, np.arange(len(ids))):
        raise ValueError('Expected contiguous zero-based session IDs')
    bars = pd.read_parquet(source / 'bars.parquet', columns=['instrument', 'session_id', 'open', 'high', 'low', 'close', 'volume'])
    instruments = sorted(bars.instrument.unique().tolist())
    lookup = {name: i for i, name in enumerate(instruments)}
    shape = (len(instruments), len(sessions), len(FEATURE_NAMES))
    features = np.lib.format.open_memmap(output / 'features.npy', mode='w+', dtype='float32', shape=shape)
    valid = np.lib.format.open_memmap(output / 'valid_bars.npy', mode='w+', dtype='bool', shape=shape[:2])
    valid[:] = False
    print(f'Building {shape} feature cache ({np.prod(shape)*4/1e9:.2f} GB)', flush=True)
    for number, (name, frame) in enumerate(bars.groupby('instrument', sort=True)):
        if frame.session_id.duplicated().any():
            raise ValueError(f'Duplicate quotes for {name}')
        row = lookup[name]
        calendar_bars = frame.drop(columns='instrument').set_index('session_id').reindex(ids)
        features[row] = selected_alpha158(calendar_bars).to_numpy(dtype=np.float32)
        valid[row, frame.session_id.to_numpy()] = True
        if (number + 1) % 250 == 0:
            print(f'Features: {number + 1}/{len(instruments)} stocks', flush=True)
    del bars
    features.flush()
    valid.flush()
    holdouts = pd.read_parquet(source / 'holdouts.parquet')
    excluded = holdouts.loc[holdouts['rank'] <= holdout_size, 'instrument'].tolist()
    splits = {}
    for split in ('train', 'validation', 'test'):
        frame = pd.read_parquet(source / f'{split}.parquet')
        if split != 'test':
            frame = frame.loc[~frame.instrument.isin(excluded)].copy()
        frame['stock_id'] = frame.instrument.map(lookup)
        if frame.stock_id.isna().any() or not (frame.session_id - frame.window_start_id == 19).all():
            raise ValueError(f'Invalid {split} windows')
        if frame.duplicated(['stock_id', 'session_id']).any():
            raise ValueError(f'Duplicate {split} windows')
        frame = frame.sort_values(['session_id', 'stock_id']).reset_index(drop=True)
        # Verify the full history of every indexed window, regardless of labels.
        for offset in range(20):
            if not valid[frame.stock_id.to_numpy(), frame.session_id.to_numpy() - offset].all():
                raise ValueError(f'{split} contains a history gap')
        frame.to_parquet(output / f'{split}.parquet', index=False)
        splits[split] = frame
    train = splits['train']
    stock_ids, session_ids = train.stock_id.to_numpy(), train.session_id.to_numpy()
    centers, scales, counts = [], [], []
    for column, name in enumerate(FEATURE_NAMES):
        values = features[stock_ids, session_ids, column]
        center, scale = robust_parameters(values)
        centers.append(center)
        scales.append(scale)
        counts.append(int(np.isfinite(values).sum()))
        print(f'Fit training scaler: {name}', flush=True)
    scaler = {'center': centers, 'scale': scales, 'finite_fit_counts': counts,
              'fit_rows': len(train), 'fit_start': str(train.date.min()), 'fit_end': str(train.date.max()),
              'fit_policy': 'unique eligible training forecast rows, independent of label availability',
              'clip': 3, 'imputation': 'zero after scaling (training median)'}
    (output / 'scaler.json').write_text(json.dumps(scaler, indent=2))
    for row in range(shape[0]):
        features[row] = normalize(features[row], centers, scales)
    features.flush()
    sources = {name: sha256(source / name) for name in ['bars.parquet', 'sessions.parquet', 'train.parquet', 'validation.parquet', 'test.parquet', 'holdouts.parquet']}
    sessions.to_parquet(output / 'sessions.parquet', index=False)
    manifest = {'feature_version': FEATURE_VERSION, 'features': FEATURE_NAMES, 'shape': list(shape),
                'instruments': instruments, 'holdout_size': holdout_size, 'excluded_instruments': excluded,
                'source_sha256': sources, 'scaler_sha256': sha256(output / 'scaler.json'),
                'splits': {name: {'rows': len(f), 'days': int(f.session_id.nunique()),
                                  'observed_labels': int(f.forward_return.notna().sum()),
                                  'start': str(f.date.min()), 'end': str(f.date.max())} for name, f in splits.items()}}
    # Manifest is the completion marker; loaders reject an interrupted cache.
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(f'Cache ready: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--data', type=Path, default=Path('data/factorvae_data'))
    parser.add_argument('--output', type=Path, default=Path('data/features20'))
    parser.add_argument('--holdout-size', type=int, choices=[0, 50, 100, 200], default=0)
    args = parser.parse_args()
    if args.archive:
        extract_archive(args.archive, args.data.parent)
    build_cache(args.data, args.output, args.holdout_size)


if __name__ == '__main__':
    main()
