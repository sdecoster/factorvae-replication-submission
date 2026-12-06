"""Table 3 / Figure 6 driver: TopK-Drop and TDrisk portfolios from saved test predictions.

Examples (from the project root):
  python scripts/run_backtest.py --predictions runs/full_seed42_test/predictions.parquet --output runs/backtest_seed42
  python scripts/run_backtest.py --signal oracle --output runs/backtest_oracle    # timing / alignment check
  python scripts/run_backtest.py --signal random --output runs/backtest_random    # ~zero-skill check

Writes daily_<variant>.csv, positions_<variant>.parquet, metrics.json and figure6.png.
Existing output directories are rejected, as with the training and evaluation scripts.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factorvae.backtest import BacktestConfig, Market, run_backtest, summarize, config_dict, PAPER_TABLE3  # noqa: E402

DATA = ROOT / 'data/factorvae_data'


def load_universe(predictions_path, signal, seed, data=DATA):
    test = pd.read_parquet(data / 'test.parquet', columns=['instrument', 'session_id', 'forward_return', 'in_csi300'])
    if signal == 'prediction':
        pred = pd.read_parquet(predictions_path, columns=['instrument', 'session_id', 'prediction', 'prediction_std'])
        frame = test.merge(pred, on=['instrument', 'session_id'], how='inner', validate='one_to_one')
        if len(frame) != len(pred):
            raise ValueError('Predictions do not align one-to-one with the test split')
    elif signal == 'oracle':
        frame = test.assign(prediction=test['forward_return'], prediction_std=0.0)
    elif signal == 'random':
        rng = np.random.default_rng(seed)
        frame = test.assign(prediction=rng.standard_normal(len(test)), prediction_std=1.0)
    else:
        raise ValueError(signal)
    frame = frame[frame['in_csi300']].dropna(subset=['prediction'])
    return frame


def plot_figure6(curves, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name, daily in curves.items():
        x = pd.to_datetime(daily['date'])
        axes[0].plot(x, 100 * daily['excess_with_cost'].cumsum(), label=name, lw=1.4)
        axes[1].plot(x, 100 * daily['return_with_cost'].cumsum(), label=name, lw=1.4)
    first = next(iter(curves.values()))
    axes[1].plot(pd.to_datetime(first['date']), 100 * first['bench'].cumsum(), label='CSI300', lw=1.4, color='black', ls='--')
    axes[0].set_title('(a) Cumulative excess return vs CSI300, net of cost')
    axes[1].set_title('(b) Cumulative return, net of cost')
    for ax in axes:
        ax.set_ylabel('%'); ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Figure 6 analogue: TopK-Drop (k=50, n=5) on the dated CSI300, 2019-2020. Cumulative sums, Qlib convention.', fontsize=9)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', type=Path, help='predictions.parquet from factorvae.evaluate on the test split')
    parser.add_argument('--signal', choices=['prediction', 'oracle', 'random'], default='prediction')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DATA, help='Directory containing the prepared market data')
    parser.add_argument('--no-plot', action='store_true', help='Skip rendering the figure')
    parser.add_argument('--eta', type=float, nargs='*', default=[1.0], help='risk-aversion weights for the TDrisk variant')
    parser.add_argument('--topk', type=int, default=50)
    parser.add_argument('--n-drop', type=int, default=5)
    parser.add_argument('--no-cost', action='store_true', help='sensitivity run with zero trading cost')
    parser.add_argument('--seed', type=int, default=42, help='only used by --signal random')
    parser.add_argument('--label', default=None, help='name for the mu-ranked variant (default from signal)')
    args = parser.parse_args()
    if args.signal == 'prediction' and not args.predictions:
        parser.error('--predictions is required with --signal prediction')
    args.output.mkdir(parents=True, exist_ok=False)

    frame = load_universe(args.predictions, args.signal, args.seed, args.data)
    bars = pd.read_parquet(args.data / 'bars.parquet', columns=['instrument', 'session_id', 'close', 'change', 'factor'])
    sessions = pd.read_parquet(args.data / 'sessions.parquet')
    first, last = int(frame.session_id.min()), int(frame.session_id.max()) + 2
    market = Market.from_handoff(bars, sessions, first, last)
    dates = sessions.set_index('session_id')['date'].astype(str)

    base = BacktestConfig(topk=args.topk, n_drop=args.n_drop)
    if args.no_cost:
        base.open_cost = base.close_cost = base.min_cost = 0.0
    variants = {args.label or f'TopK-Drop ({args.signal})': (base, frame.assign(score=frame['prediction']))}
    if args.signal == 'prediction':
        for eta in args.eta:
            cfg = BacktestConfig(**{**config_dict(base), 'risk_aversion': eta})
            variants[f'TDrisk eta={eta:g}'] = (cfg, frame.assign(score=frame['prediction'] - eta * frame['prediction_std']))

    report = {'signal': args.signal, 'predictions': str(args.predictions) if args.predictions else None,
              'data': {'test_rows_csi300': int(len(frame)), 'forecast_days': int(frame.session_id.nunique()),
                       'first_forecast_date': dates[first], 'last_forecast_date': dates[int(frame.session_id.max())]},
              'paper_table3': PAPER_TABLE3, 'variants': {}}
    curves = {}
    for name, (cfg, scores) in variants.items():
        daily, positions = run_backtest(scores[['instrument', 'session_id', 'score']], market, cfg)
        daily.insert(0, 'date', dates.reindex(daily.index).to_numpy())
        slug = name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('=', '')
        daily.to_csv(args.output / f'daily_{slug}.csv')
        positions.to_parquet(args.output / f'positions_{slug}.parquet', index=False)
        report['variants'][name] = {'config': config_dict(cfg), **summarize(daily)}
        curves[name] = daily
        q = report['variants'][name]['table3_qlib_convention']['excess_return_with_cost']
        print(f"{name:28s} AR {q['annualized_return']:+.2%}  IR {q['information_ratio']:.2f}  MDD {q['max_drawdown']:.2%}  "
              f"days {q['days']}  avg holdings {report['variants'][name]['avg_holdings']:.1f}", flush=True)
    if not args.no_plot:
        plot_figure6(curves, args.output / 'figure6.png')
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
