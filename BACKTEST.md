# Table 3 / Figure 6: TopK-Drop backtest on the CSI 300

Qlib-convention re-implementation of the paper's Experiment 3 (the paper defers
the strategy and the "strict backtest" to Qlib, footnote 2). FactorVAE portfolios
only; the paper's seven baseline portfolios are not backtested.

## Assumptions (all in `factorvae/backtest.py`)

| Choice | Setting |
| --- | --- |
| Timing | score dated t trades at the close of t+1, earns close(t+1) to close(t+2): the training label |
| Universe | stocks flagged `in_csi300` on the forecast day (dated membership) |
| Rebalancing | Qlib-style TopK-Drop, target k = 50 and up to n = 5 replacements. Rank holdings and top candidates together. Plan replacements before applying execution constraints. Blocked sells can leave more than 50 names. Surviving positions keep their share counts and their weights drift. |
| Costs | Qlib benchmark-config settings: 5 bps buy, 15 bps sell, min 5 CNY, 100-share lots, 95% of cash deployed |
| Tradability | no bar on the trade session: no trade; change >= +9.5% blocks buys, <= -9.5% blocks sells; blocked sells stay held |
| Metrics | Qlib `risk_analysis` on daily excess = portfolio - CSI 300 - cost: AR = mean x 238, SR = mean / std x sqrt(238), MDD on the cumulative sum |
| TDrisk eta | unreported in the paper; sweep over {0.02, 0.1, 0.5, 1}, none selected |

## Results (test 2019-01-02 to 2020-12-31, 487 days, net of costs)

| Portfolio | AR excess | SR | MDD | AR excess, gross of cost | Daily turnover (one-sided) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **FactorVAE seed 42, TopK-Drop** | **+5.03%** | **0.66** | **8.30%** | +9.68% | 9.8% |
| seed 42, TDrisk eta = 0.02 | +3.58% | 0.49 | 7.84% | +8.20% | 9.8% |
| seed 42, TDrisk eta = 0.1 | +0.26% | 0.04 | 12.25% | +4.92% | 9.8% |
| seed 42, TDrisk eta = 0.5 | -16.84% | -2.02 | 34.35% | -12.13% | 9.9% |
| FactorVAE seed 0, TopK-Drop | -0.39% | -0.05 | 12.39% | +4.18% | 9.7% |
| *Paper, FactorVAE* | *15.32%* | *1.92* | *4.47%* | | |
| *Paper, FactorVAE (TDrisk)* | *16.32%* | *2.09* | *4.50%* | | |
| *Paper, CA / Trans / Linear* | *3.62 / 4.79 / 0.01%* | *0.47 / 0.62 / 0.02* | *7.00 / 5.01 / 8.02%* | | |

Compounded totals over the P&L window (2019-01-04 to 2021-01-05): seed 42 portfolio +98.9%, CSI 300 price index +81.1% (the index excludes dividends, the stock closes include them; the paper's Qlib benchmark has the same bias).
Cost drag is 4.7 points a year (10% one-sided daily turnover x 20 bps round trip x 238 days).

Controls replayed for this submission: a random score gives -6.52% AR and
the realized label used as a perfect-foresight score gives +269.40% AR.
The latter is a timing control that uses future returns by construction.
See the [random](reports/backtest/controls/random.json) and
[oracle](reports/backtest/controls/oracle.json) reports.

![Figure 6 analogue](reports/backtest/figure6.png)

Reading: with seed 42's Rank IC of 0.044 (paper 0.055), the portfolio beats the
CSI 300 by about 5 points a year, a third of the paper's 15.3%, roughly where the
paper's CA and Transformer baselines sit. Seed 0 (Rank IC 0.023) earns a 4-point
gross excess that costs consume. Most of seed 42's excess accrues March to July
2020 and half is given back in the second half of 2020.

## What didn't work

- **TDrisk.** Any eta above about 0.02 lowers AR and raises drawdown, the opposite
  of Table 3. On a median day the cross-sectional std of mu is 0.0014 and that of
  sigma is 0.0052, so from eta of roughly 0.3 the sigma term dominates the ranking
  and the portfolio becomes a low-volatility screen, which lags a market up 81%;
  AR declines monotonically in eta from 0.02 onwards. sigma is informative
  (Spearman 0.32 with realised |return|), but with eta unreported we do not pick one
  on the test set. Not reproduced.
- **Seed instability.** Seed 42 vs seed 0: 0.021 of Rank IC and 5.4 points of
  excess return; the paper reports a five-seed std of 0.004 for Rank IC.
- A missing bar is treated as a suspension; vendor gaps make this slightly
  conservative. Partial fills are not modelled.
- Seed 42 held more than 50 names on 77 of 487 days (maximum 52). Seed 0
  did so on 89 days (maximum 53). The simulator plans buys from intended
  sales, then processes execution constraints using available cash. The
  50-name parameter is a target under this implementation.

Reference implementation consulted: [Qlib portfolio signal strategies](https://github.com/microsoft/qlib/blob/main/qlib/contrib/strategy/signal_strategy.py).

## Run

```sh
python scripts/run_backtest.py --predictions runs/full_seed42_test/predictions.parquet --output runs/backtest_seed42 --eta 0.02 0.1 0.5 1
python scripts/run_backtest.py --predictions runs/full_seed0_test/predictions.parquet --output runs/backtest_seed0 --eta 0.02
python scripts/run_backtest.py --signal oracle --output runs/backtest_oracle   # timing check; --signal random for the zero-skill check
python scripts/plot_figure6.py --output figure6.png "FactorVAE seed 42=runs/backtest_seed42/daily_topk-drop_prediction.csv" "TDrisk eta=0.02, seed 42=runs/backtest_seed42/daily_tdrisk_eta0.02.csv" "FactorVAE seed 0=runs/backtest_seed0/daily_topk-drop_prediction.csv"
```

About 25 s per run on CPU. Needs `data/factorvae_data/` from the handoff archive and a
`predictions.parquet` from `factorvae.evaluate`. Outputs: `daily_<variant>.csv`,
`positions_<variant>.parquet`, `metrics.json`, `figure6.png`.
