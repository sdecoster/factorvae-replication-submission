"""Combine daily backtest curves from several runs into one Figure 6 analogue.

Example:
  python scripts/plot_figure6.py --output reports/figures/figure6_seed42_seed0.png \
      "FactorVAE seed 42=runs/backtest_seed42/daily_topk-drop_prediction.csv" \
      "TDrisk eta=0.02, seed 42=runs/backtest_seed42/daily_tdrisk_eta0.02.csv" \
      "FactorVAE seed 0=runs/backtest_seed0/daily_topk-drop_prediction.csv"
"""
import argparse
from pathlib import Path
import pandas as pd

SERIES = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac']  # fixed categorical order
BENCH = '#666666'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('curves', nargs='+', help='"label=path/to/daily_*.csv"')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), constrained_layout=True)
    bench = None
    for i, spec in enumerate(args.curves):
        label, path = spec.rsplit('=', 1)
        d = pd.read_csv(path)
        x = pd.to_datetime(d['date'])
        excess, absolute = 100 * d['excess_with_cost'].cumsum(), 100 * d['return_with_cost'].cumsum()
        for ax, y in ((axes[0], excess), (axes[1], absolute)):
            ax.plot(x, y, color=SERIES[i], lw=1.6, label=f'{label}  ({y.iloc[-1]:+.0f}%)')
        bench = (x, 100 * d['bench'].cumsum()) if bench is None else bench
    axes[1].plot(*bench, color=BENCH, lw=1.4, ls='--', label=f'CSI300  ({bench[1].iloc[-1]:+.0f}%)')
    axes[0].axhline(0, color='#bbbbbb', lw=.8)
    axes[0].set_title('(a) Cumulative excess return over CSI300, net of cost (%)', fontsize=10, loc='left')
    axes[1].set_title('(b) Cumulative return, net of cost (%)', fontsize=10, loc='left')
    for ax in axes:
        ax.grid(axis='y', color='#eeeeee'); ax.spines[['top', 'right']].set_visible(False)
        ax.margins(x=0.02); ax.tick_params(labelsize=8); ax.legend(frameon=False, fontsize=8, loc='upper left')
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    fig.suptitle('TopK-Drop (k=50, n=5) on the dated CSI 300, test period 2019-2020. Cumulative sums of daily returns (Qlib convention).',
                 fontsize=9, x=0.01, ha='left')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)


if __name__ == '__main__':
    main()
