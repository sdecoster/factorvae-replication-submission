"""Daily cross-sections; each stock history ends on the forecast session."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .features import FEATURE_VERSION


class DailyDataset:
    def __init__(self, cache, split, max_days=None):
        self.cache = Path(cache)
        self.manifest = json.loads((self.cache / 'manifest.json').read_text())
        if self.manifest['feature_version'] != FEATURE_VERSION:
            raise ValueError('Feature cache version mismatch; rebuild cache')
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Unknown split')
        if max_days is not None and max_days < 1:
            raise ValueError('max_days must be positive')
        self.features = np.load(self.cache / 'features.npy', mmap_mode='r')
        frame = pd.read_parquet(self.cache / f'{split}.parquet')
        days = np.sort(frame.session_id.unique())
        if max_days is not None:
            days = days[:max_days]
        self.frame = frame.loc[frame.session_id.isin(days)].reset_index(drop=True)
        self.groups = list(self.frame.groupby('session_id', sort=True).indices.values())
        if not self.groups:
            raise ValueError(f'Empty {split} dataset')

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        frame = self.frame.iloc[self.groups[index]]
        stocks = frame.stock_id.to_numpy()
        ends = frame.session_id.to_numpy()
        times = ends[:, None] - np.arange(19, -1, -1)
        x = np.array(self.features[stocks[:, None], times], copy=True)
        y = frame.forward_return.to_numpy(dtype=np.float32, copy=True)
        return torch.from_numpy(x), torch.from_numpy(y), frame
