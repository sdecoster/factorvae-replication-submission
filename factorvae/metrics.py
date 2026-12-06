"""Daily Spearman Rank IC, and unannualized ICIR (population std)."""
import numpy as np
from scipy.stats import rankdata


def rank_ic(predictions, labels):
    valid = np.isfinite(predictions) & np.isfinite(labels)
    if valid.sum() < 2:
        return float('nan')
    p, y = rankdata(predictions[valid]), rankdata(labels[valid])
    if p.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(p, y)[0, 1])


def summarize(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    mean = float(finite.mean()) if len(finite) else None
    std = float(finite.std(ddof=0)) if len(finite) else None
    return {'rank_ic': mean, 'rank_icir': mean / std if std and len(finite) > 1 else None,
            'scored_days': len(finite), 'unscorable_days': len(values) - len(finite)}
