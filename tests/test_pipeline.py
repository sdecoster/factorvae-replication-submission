import json
import numpy as np
import pandas as pd
import pytest
from factorvae.features import selected_alpha158, FEATURE_NAMES, FEATURE_VERSION, robust_parameters, normalize
from factorvae.data import DailyDataset
from factorvae.metrics import rank_ic, summarize
from factorvae.prepare import build_cache


def bars(n=100):
    t = np.arange(n, dtype=float)
    close = 10 + .1*t + .3*np.sin(t)
    return pd.DataFrame({'open': close-.1, 'high': close+.5, 'low': close-.5,
                         'close': close, 'volume': 100 + t*t})


def test_features_do_not_use_future():
    original = bars()
    altered = original.copy()
    altered.loc[80:, :] *= 100
    pd.testing.assert_frame_equal(selected_alpha158(original).iloc[:80], selected_alpha158(altered).iloc[:80])


def test_ols_against_independent_fit():
    frame = bars()
    features = selected_alpha158(frame)
    y = frame.close.iloc[-5:].to_numpy()
    x = np.arange(5)
    fitted = np.polyval(np.polyfit(x, y, 1), x)
    assert features.RESI5.iloc[-1] == pytest.approx((y[-1] - fitted[-1])/y[-1], abs=1e-12)
    assert features.RSQR5.iloc[-1] == pytest.approx(1 - ((y-fitted)**2).sum()/((y-y.mean())**2).sum())
    assert features.ROC60.iloc[-1] == pytest.approx(frame.close.iloc[-61]/frame.close.iloc[-1])
    assert features.STD5.iloc[-1] == pytest.approx(y.std(ddof=1)/y[-1])


def test_calendar_gaps_not_compressed_or_filled():
    frame = bars()
    frame.loc[70, :] = np.nan
    features = selected_alpha158(frame)
    assert features.RESI5.iloc[70:75].isna().all()
    assert np.isfinite(features.RESI5.iloc[75])
    assert np.isnan(features.CORD5.iloc[75])  # one-session ratio also needs the missing bar
    assert np.isfinite(features.CORD5.iloc[76])
    assert features.RSQR60.iloc[70:].isna().all()


def test_scaling_and_metrics():
    center, scale = robust_parameters(np.array([1, 2, 3, np.nan]))
    assert center == 2
    assert scale == pytest.approx(1.4826)
    result = normalize(np.array([np.nan, 2, 1e8]), center, scale)
    np.testing.assert_array_equal(result, [0, 0, 3])
    assert rank_ic(np.array([2., 1., 3.]), np.array([2., 1., np.nan])) == pytest.approx(1)
    assert np.isnan(rank_ic(np.ones(3), np.arange(3)))
    assert summarize([.1, .3, np.nan])['rank_icir'] == pytest.approx(2)


def write_handoff(path, future_multiplier=1):
    path.mkdir()
    dates = pd.bdate_range('2010-01-01', periods=130)
    pd.DataFrame({'session_id': np.arange(130), 'date': dates}).to_parquet(path/'sessions.parquet')
    all_bars = []
    for name, multiplier in [('A', 1), ('B', 2), ('C', 3)]:
        frame = bars(130) * multiplier
        frame.loc[100:] *= future_multiplier
        frame['instrument'] = name
        frame['session_id'] = np.arange(130)
        all_bars.append(frame)
    pd.concat(all_bars).to_parquet(path/'bars.parquet')
    pd.DataFrame({'instrument': ['C'], 'rank': [1]}).to_parquet(path/'holdouts.parquet')
    for split, days in [('train', [80, 81]), ('validation', [105, 106]), ('test', [120, 121])]:
        rows = []
        for day in days:
            for name in ['A', 'B', 'C']:
                rows.append({'instrument': name, 'session_id': day, 'window_start_id': day-19,
                             'date': dates[day], 'forward_return': np.nan if name == 'B' else .01})
        pd.DataFrame(rows).to_parquet(path/f'{split}.parquet')


def test_cache_scaler_no_future_leakage_and_holdout(tmp_path):
    for version, multiplier in [('one', 1), ('two', 100)]:
        source, cache = tmp_path/version, tmp_path/(version+'cache')
        write_handoff(source, multiplier)
        build_cache(source, cache, holdout_size=50)
    a = json.loads((tmp_path/'onecache'/'scaler.json').read_text())
    b = json.loads((tmp_path/'twocache'/'scaler.json').read_text())
    assert a == b
    assert a['fit_rows'] == 4  # includes missing labels; excludes held-out C
    train = DailyDataset(tmp_path/'onecache', 'train')
    x, y, frame = train[0]
    assert x.shape == (2, 20, 20)
    assert np.isnan(y.numpy()[1])
    assert set(frame.instrument) == {'A', 'B'}
    assert np.isfinite(x.numpy()).all()
    test = DailyDataset(tmp_path/'onecache', 'test')
    assert set(test[0][2].instrument) == {'A', 'B', 'C'}
    cache = np.load(tmp_path/'onecache'/'features.npy', mmap_mode='r')
    np.testing.assert_array_equal(x.numpy()[0], cache[0, 61:81])


def test_constant_correlation_is_missing():
    frame = bars()
    frame['volume'] = 100
    result = selected_alpha158(frame)
    assert result.CORR5.iloc[-1:].isna().all()
    assert result.CORD5.iloc[-1:].isna().all()


def test_selected_formulas_against_direct_calculation():
    frame = bars(100)
    result = selected_alpha158(frame).iloc[-1]
    c, v, o = frame.close.to_numpy(), frame.volume.to_numpy(), frame.open.to_numpy()
    ratios = c[1:] / c[:-1]
    volume_ratios_log = np.log1p(v[1:] / v[:-1])
    weighted = np.abs(ratios - 1) * v[1:]
    for w in (5, 10, 20, 60):
        assert result[f'CORR{w}'] == pytest.approx(np.corrcoef(c[-w:], np.log1p(v[-w:]))[0, 1], abs=1e-8)
        if w != 20:
            assert result[f'CORD{w}'] == pytest.approx(np.corrcoef(ratios[-w:], volume_ratios_log[-w:])[0, 1], abs=1e-8)
        if w in (5, 60):
            assert result[f'WVMA{w}'] == pytest.approx(weighted[-w:].std(ddof=1) / weighted[-w:].mean())
    assert result.KLEN == pytest.approx((frame.high.iloc[-1] - frame.low.iloc[-1]) / o[-1])
    assert result.KLOW == pytest.approx((min(o[-1], c[-1]) - frame.low.iloc[-1]) / o[-1])
    assert result.VSTD5 == pytest.approx(v[-5:].std(ddof=1)/v[-1])
