# FactorVAE replication

Baruch MFE, Deep Learning in Finance, Group 4. Duan, Yitong, Lei Wang,
Qizhong Zhang, and Jian Li (2022). “FactorVAE: A Probabilistic Dynamic Factor
Model Based on Variational Autoencoder for Predicting Cross-Sectional Stock
Returns.” *Proceedings of the AAAI Conference on Artificial Intelligence* 36(4),
4468–4476. [Paper](https://cdn.aaai.org/ojs/20369/20369-13-24382-1-2-20220628.pdf)

We independently implemented FactorVAE's posterior-to-prior training and
history-only inference, with a GRU baseline, a prior-only ablation, and an SFM
baseline. We also tested ranked GRU training targets and a CSI 300 TopK-Drop
portfolio with transaction costs and uncertainty-adjusted ranking. The scope is
a partial Table 1 replication and a FactorVAE-only Table 3 and Figure 6
analogue. The paper's full baseline suite, held-out-stock model fits, and
five-seed full FactorVAE sweep were outside the completed scope.

### Why this scope

The prior-only fit tests whether learning from a return-conditioned posterior
helps a model that must forecast from price and volume history alone. GRU
provides a matched sequence-model baseline on the same data and validation
rule. SFM adds a recurrent baseline that models periodic signals. We focused
on these comparisons and one portfolio rule to test whether better stock
rankings translate into returns after costs. We used the broader available
A-share universe for prediction and dated CSI 300 membership for trading,
where we could reconstruct both constituent history and a benchmark. The
available retrospective archives differ from the paper's original data.

## Results

Training uses 2010–2017, validation uses 2018, and test uses 2019–2020
(487 scored days). Rank IC is the mean of daily cross-sectional Spearman
correlations against realized forward returns. Rank ICIR is that mean divided
by the population standard deviation of daily correlations. The ± values
below describe variation across seeds for the completed five-seed comparisons.

| Table 1 analogue | Our seeds | Our Rank IC | Paper Rank IC | Our Rank ICIR | Paper Rank ICIR |
| --- | --- | ---: | ---: | ---: | ---: |
| FactorVAE | 42 | 0.0444 | 0.055 ± 0.004 | 0.5758 | 0.568 ± 0.044 |
| FactorVAE | 0 | 0.0235 | 0.055 ± 0.004 | 0.2704 | 0.568 ± 0.044 |
| FactorVAE-prior | 5 seeds | 0.0454 ± 0.0071 | 0.042 ± 0.003 | 0.4530 ± 0.0630 | 0.384 ± 0.033 |
| GRU, raw-return targets | 5 seeds | 0.0354 ± 0.0111 | 0.032 ± 0.002 | 0.2875 ± 0.0450 | 0.398 ± 0.031 |
| GRU, ranked targets | 5 seeds | 0.0656 ± 0.0019 | — | 0.7372 ± 0.0521 | — |
| SFM | 42 | 0.0240 | 0.037 ± 0.001 | 0.4037 | 0.456 ± 0.004 |
| SFM | 0 | 0.0134 | 0.037 ± 0.001 | 0.2253 | 0.456 ± 0.004 |

Ranked-target GRU changed only the training label transformation in the paired
test. It improved Rank IC for every matched seed on this test period. Validation
and test scoring continued to use realized returns. See the [comparison
report and leakage checks](reports/comparisons/README.md).

| Table 3 analogue, net excess vs. CSI 300 | Annualized excess return | Information ratio | Maximum drawdown |
| --- | ---: | ---: | ---: |
| Paper FactorVAE | +15.32% | 1.92 | −4.47% |
| Our FactorVAE, seed 42 | +5.03% | 0.66 | −8.30% |
| Our FactorVAE, seed 0 | −0.39% | −0.05 | −12.39% |
| Paper FactorVAE with TDrisk | +16.32% | 2.09 | −4.50% |
| Our TDrisk, seed 42, eta = 0.02 sensitivity | +3.58% | 0.49 | −7.84% |

See the [Figure 6 analogue](reports/backtest/figure6.png) and
[backtest methodology](BACKTEST.md) for benchmark, timing, costs, and controls.
Eta = 0.02 is one point in a reported sensitivity sweep.

## Run

Use Python 3.11 or 3.12. From the repository root:

```sh
python -m venv .venv
# Activate with `source .venv/bin/activate` on macOS/Linux,
# or `.\.venv\Scripts\Activate.ps1` in PowerShell.
python -m pip install -r requirements.txt
python -m pytest -q
python scripts/reproduce.py verify
```

The verify command recalculates the two headline comparisons from the saved
daily series in seconds. It requires only the Python standard library. The
same entry point can rebuild the features, train, test, and backtest seed 42
from scratch. Use a GPU for the full fit and allow several GB for data and
feature files.

For a quick model check without market data, run
`python -m factorvae.smoke --device cpu`. Its synthetic batches exercise
optimization and inference.

```sh
python scripts/reproduce.py train --fetch --device auto --backtest
```

Use `--archive /path/to/factorvae_data_handoff.zip` or
`--data /path/to/factorvae_data` in place of `--fetch` if you already have the
inputs. Add `--seeds 42 0` to run both full-model seeds. The archived fits
used PyTorch 2.2.2 on Apple MPS and CPU test evaluation. Hardware and library
versions can change the fit and the selected checkpoint. The downloader
checks both release archives against pinned SHA-256 hashes. See [data
provenance](DATA.md) and the [training workflow](TRAINING.md).

## What didn't work

- Full FactorVAE Rank IC moved from 0.0444 to 0.0235 across the two seeds. The
  corresponding portfolio's excess return fell from +5.03% to −0.39% after costs.
  Two seeds give limited evidence of repeatability or an advantage over the
  prior-only variant.
- The TDrisk sweep did not reproduce the paper's return or information-ratio
  gains. The paper omits its uncertainty penalty weight. Increasing the penalty
  hurt performance substantially on our split.
- The trading rule targets 50 positions. Blocked sells can leave the
  portfolio above target. The two TopK-Drop runs held up to 52 and 53 names.
- Raw-return GRU roughly matched the paper's Rank IC, with a lower ICIR.
  Ranked targets increased both on the reused test period. An untouched period
  would provide a stronger check on generalization.
- SFM finished two seeds. Seed 1 stopped after epoch 6, seeds 2 and 3 did not
  start, and the full-model seed 1 archive contains no scored result.
- Our retrospective data sources, market coverage, feature selection details,
  and backtest assumptions can differ from the paper's original inputs.

## Repository layout

- `factorvae/` contains reusable models, features, split preparation, training,
  evaluation, and backtest mechanics.
- `scripts/` contains the headline driver, data fetch/rebuild workflow,
  backtest and figure commands, and the original full-model seed utilities.
- `reports/` contains daily aggregate metrics, results, and the portfolio figure.
- `notebooks/` preserves the historical Colab runs and trainer sources for
  provenance. Use the standalone Python driver above to reproduce the results.
- `tests/` exercises the models, daily pipeline, and seed handling.

The submission integrates the [original team model
repository](https://github.com/arshdeep11112000/factorvae-replication) through
its documented seed-42 result, the later full-model source and seed-0 artifacts
from the team handoff, the portfolio implementation and reports from the
backtest handoff, and the GRU, prior-only, and SFM comparison work.
Market-data extracts, stock-level predictions, checkpoints, and environments
are kept locally. See [AI use](AI_USAGE.md).
