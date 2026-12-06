"""Selected Alpha158 formulas, evaluated on an unfilled exchange calendar.

Require complete rolling windows (a documented stricter policy than Qlib's
partial-window operators). Undefined features are imputed only after scaling.
"""
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    'RESI5', 'WVMA5', 'RSQR5', 'KLEN', 'RSQR10', 'CORR5', 'CORD5', 'CORR10',
    'ROC60', 'RESI10', 'VSTD5', 'RSQR60', 'CORR60', 'WVMA60', 'STD5',
    'RSQR20', 'CORD60', 'CORD10', 'CORR20', 'KLOW',
]
FEATURE_VERSION = 'alpha158-selected20-strict-windows-v1'


def rolling_correlation(left, right, window):
    result = left.rolling(window).corr(right)
    nonconstant = (left.rolling(window).std() > 1e-12) & (right.rolling(window).std() > 1e-12)
    return result.where(nonconstant & np.isfinite(result)).clip(-1, 1)


def regression_features(close, window):
    """OLS of price on session offset: endpoint residual/price and R squared."""
    values = np.lib.stride_tricks.sliding_window_view(close.to_numpy(dtype=float), window)
    centered_time = np.arange(window, dtype=float) - (window - 1) / 2
    mean = values.mean(axis=1)
    centered = values - mean[:, None]
    cross = centered @ centered_time
    time_ss = centered_time @ centered_time
    price_ss = (centered ** 2).sum(axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        rsqr = cross ** 2 / (time_ss * price_ss)
        residual = (values[:, -1] - mean - cross / time_ss * centered_time[-1]) / values[:, -1]
    def pad(a):
        return pd.Series(np.r_[np.full(window - 1, np.nan), a], index=close.index)
    return pad(residual), pad(np.clip(rsqr, 0, 1))


def selected_alpha158(bars):
    """bars has calendar-indexed open/high/low/close/volume, gaps left NaN."""
    if len(bars) < 60:
        # Pad only at the left; never introduce observations or fill gaps.
        extended = pd.concat([pd.DataFrame(np.nan, index=range(60-len(bars)), columns=bars.columns), bars], ignore_index=True)
        result = selected_alpha158(extended).iloc[-len(bars):].copy()
        result.index = bars.index
        return result
    c, v, o = bars.close.astype(float), bars.volume.astype(float), bars.open.astype(float)
    ratio = c / c.shift(1)
    volume_ratio_log = np.log1p(v / v.shift(1))
    weighted_move = (ratio - 1).abs() * v
    result = {'KLEN': (bars.high - bars.low) / o,
              'KLOW': (np.minimum(o, c) - bars.low) / o,
              'ROC60': c.shift(60) / c,
              'STD5': c.rolling(5).std(ddof=1) / c,
              'VSTD5': v.rolling(5).std(ddof=1) / (v + 1e-12)}
    for w in (5, 10, 20, 60):
        residual, rsqr = regression_features(c, w)
        result[f'RSQR{w}'] = rsqr
        if w in (5, 10):
            result[f'RESI{w}'] = residual
        result[f'CORR{w}'] = rolling_correlation(c, np.log1p(v), w)
        if w != 20:
            result[f'CORD{w}'] = rolling_correlation(ratio, volume_ratio_log, w)
        if w in (5, 60):
            result[f'WVMA{w}'] = weighted_move.rolling(w).std(ddof=1) / (weighted_move.rolling(w).mean() + 1e-12)
    return pd.DataFrame(result, index=bars.index)[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan)


def robust_parameters(values):
    """One feature's finite training observations only."""
    values = values[np.isfinite(values)].astype(np.float64)
    if not len(values):
        raise ValueError('Feature has no finite training observations')
    median = float(np.median(values))
    scale = float(max(1.4826 * np.median(np.abs(values - median)), 1e-8))
    return median, scale


def normalize(values, center, scale):
    z = (values - np.asarray(center)) / np.asarray(scale)
    return np.nan_to_num(np.clip(z, -3, 3), nan=0, posinf=0, neginf=0).astype(np.float32)
