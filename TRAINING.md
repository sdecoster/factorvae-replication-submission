# Feature preparation and training

For the submission entry point, see the [README](README.md). The historical
run notes and seed utilities below describe the original upstream checkout.

## Verified local run

The artifacts below describe the development workspace; they are not included
in a fresh clone. Recreate them with the commands in this guide and the data
handoff archive.

The complete feature cache is available at `data/features20`: 4,204 stocks,
2,776 calendar sessions, and 20 features. The splits contain 1,942 training,
241 validation, and 487 test forecast days. The original 14 model/pipeline tests passed on CPU; the later suite, including
seed aggregation, passed all 16 tests.

`runs/pilot` contains a two-epoch pilot on the first 20 training days and
10 validation days. Epoch-mean training loss fell from 0.6830 to 0.4450.
The selected checkpoint is epoch 1, with validation Rank IC -0.00875 and
ICIR -0.12389. Reloading it reproduced the same metrics;
`runs/pilot_validation` contains its predictions and scoring outputs.
These limited results validate execution only.

A subsequent full seed-42 run is available in `runs/full_seed42`. It completed
16 epochs on the recorded MPS device, selecting epoch 11 by validation Rank IC.
Full test evaluation and independent metric checks are now complete: test
Rank IC is 0.044407 and ICIR is 0.575757 across 487 days. Reloaded CPU validation
agrees with the recorded selection metric to within 1e-5. CUDA remains
unverified. See [REPLICATION_STATUS.md](REPLICATION_STATUS.md) for the results,
paper comparison, data differences, and remaining experiments.

The commands below run from the project directory. On this Mac use
`.venv311/bin/python` in place of `python`. On Colab, upload the source and
`factorvae_data_handoff.zip`, install `requirements.txt`, and enable a GPU
runtime. The prepared cache can also be copied between machines.

## Prepare once

```sh
python -m factorvae.prepare --archive factorvae_data_handoff.zip --output data/features20
```

Preparation extracts the archive under `data/factorvae_data`, builds a roughly
0.93 GB float32 feature array indexed by stock and exchange session, verifies
all 20-session input windows, and writes train/validation/test indices and
`scaler.json`. `manifest.json` records features, instruments, source hashes,
split counts, and the scaler checksum. It is written last: an interrupted
build cannot be loaded as a complete cache. Use a new output directory for a
rebuild; existing caches and runs are never overwritten.

## Small real-data run

```sh
python -m factorvae.train --output runs/pilot --epochs 2 --max-train-days 20 --max-validation-days 10 --device auto
python -m factorvae.evaluate --checkpoint runs/pilot/best.pt --output runs/pilot_validation --split validation --max-days 10
```

Limits take the first chronological days, with complete cross-sections.
These runs check execution and are marked `limited_run`; they do not reproduce
paper performance. Scaling still uses the entire training split, so a pilot
is not a historical walk-forward backtest of its first 20 dates.

## Full training and separate test evaluation

```sh
python -m factorvae.train --output runs/full_seed42 --epochs 30 --patience 5 --device auto
python -m factorvae.evaluate --checkpoint runs/full_seed42/best.pt --output runs/full_seed42_test --split test --device auto
```

### Matched GRU and FactorVAE-prior

Use the same full-universe cache for both variants. Both train on complete daily
cross-sections and select checkpoints by validation Rank IC with the same
default settings as the original run. GRU uses one recurrent layer, a linear
return head and mean squared error on observed raw returns. FactorVAE-prior
uses the history-only path and direct marginal Gaussian negative log likelihood.
Its shared weights start at the same values as full FactorVAE when initialized
with the same seed and runtime. The ablation removes the posterior and KL term.

On a CUDA host, measure one short run per model before allocating time to
additional seeds. These outputs are explicitly marked as limited runs.

```sh
python -u -m factorvae.train --model-kind gru --seed 42 --device cuda --output runs/gru_pilot --epochs 1 --max-train-days 100 --max-validation-days 20
python -u -m factorvae.train --model-kind prior --seed 42 --device cuda --output runs/prior_pilot --epochs 1 --max-train-days 100 --max-validation-days 20
```

Run the two full seed-42 fits and evaluate selected checkpoints on the full
test split. Start each training on its own GPU when two are available, or
use measured throughput to decide whether to share a single GPU.

```sh
python -u -m factorvae.train --model-kind gru --seed 42 --device cuda --output runs/gru_seed42
python -u -m factorvae.train --model-kind prior --seed 42 --device cuda --output runs/prior_seed42
python -u -m factorvae.evaluate --checkpoint runs/gru_seed42/best.pt --output runs/gru_seed42_test --split test --device cpu
python -u -m factorvae.evaluate --checkpoint runs/prior_seed42/best.pt --output runs/prior_seed42_test --split test --device cpu
```

Test outputs contain all eligible stocks, including rows without observed
returns. GRU emits point forecasts. FactorVAE-prior also emits a standard
deviation. For the comparison, verify both evaluations have 487 scored days
and use the same feature-cache manifest. The published full FactorVAE numbers
are in `reports/full_seed42.json`. Use the original repository revision
`77c9cbd` and original artifacts for the source-hash-locked seed-42 audit or
additional full-model seeds. These variant entry points change trainer source
hashes.

### Rank-normalized GRU and SFM

The [comparison report](reports/comparisons/README.md) records all completed
seeds and links to their metrics and audits. The
[Colab experiment notebook](notebooks/colab_experiments.ipynb) preserves the
exact rank-target transform, paired leakage audit, and SFM training workflow.
The SFM recurrence was checked against [Qlib's SFM implementation](https://github.com/microsoft/qlib/blob/main/qlib/contrib/model/pytorch_sfm.py).
The notebooks use the private handoff archive and the original
`factorvae-comparisons.zip` code bundle. The historical trainer sources under
`notebooks/historical/` preserve the two earlier variants for source-hash
verification.

Run the SFM baseline with raw-return targets using the same feature cache.
Store progress at each completed epoch for restartable fits.

```sh
python -u -m factorvae.train --model-kind sfm --seed 42 --device cuda --save-progress --output runs/sfm_seed42
python -u -m factorvae.evaluate --checkpoint runs/sfm_seed42/best.pt --output runs/sfm_seed42_test --split test --device cpu
```

Use `--device cuda` on a compatible NVIDIA runtime, `--device mps` when
PyTorch reports MPS available on the host, or `--device cpu` for CPU execution.
This project has a completed MPS training run and CPU evaluation. Defaults are Adam
at 0.0002, gradient norm clipping at 1, H=64, K=10, M=20, KL weight 1, and seed
42. These training settings are starting choices, not recovered author
hyperparameters. A batch is one complete forecast-day cross-section. Days
are shuffled per epoch. No stock-level batch splitting is performed.

Checkpoint selection and early stopping use mean validation Rank IC; test
labels are never used for training or checkpoint selection. The test command
must be run separately. Evaluation reports daily Spearman correlations using
average ranks for ties and unannualized ICIR = mean daily IC / population
standard deviation. Constant or insufficient cross-sections are reported as
unscorable, not assigned zero. Predictions include the marginal return mean
and standard deviation for every eligible stock, including unknown labels.

Training writes `config.json`, `history.json`, `best.pt`, and
`best_validation_daily.csv`. The checkpoint contains model/optimizer weights,
configuration, feature names, and preprocessing parameters. Config records
source code hashes, cache manifest hash, seed and library versions.
Evaluation writes predictions in Parquet, daily metrics in CSV, and summary
metrics in JSON. Runs with different feature manifests are rejected. This
version starts fresh runs; it does not resume interrupted training.

## Features and replication choices

The selected list comes from the [official Qlib GRU Alpha158 configuration](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml):

```text
RESI5 WVMA5 RSQR5 KLEN RSQR10 CORR5 CORD5 CORR10 ROC60 RESI10
VSTD5 RSQR60 CORR60 WVMA60 STD5 RSQR20 CORD60 CORD10 CORR20 KLOW
```

Formulas follow [Qlib's Alpha158 loader](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py).
The implementation computes OLS endpoint residuals and R-squared, candle
shape, lagged-price ratio, sample standard deviations, price/log-volume
correlations, ratio correlations, and volume-weighted absolute-return
variability. Only OHLCV bars are feature inputs; IDs, dates, adjustment
factors and forward returns are not features. The repository's local source
and run hashes fix the implementation even if upstream `main` changes.

Important differences and assumptions:

- The feature list is inferred from Qlib's time-series configuration; the
  authors' exact Qlib revision and preprocessing settings remain unverified.
- Each stock is first reindexed to the exchange calendar. No bar or feature
  is forward-filled or backfilled. Rolling features require full observed
  windows, stricter than Qlib's partial-window operators. A missing earlier
  bar can make a 60-day feature unavailable even when the 20-day model input
  is eligible. Undefined or degenerate features remain NaN until scaling.
- Feature scaling uses the median and 1.4826 times median absolute deviation
  of eligible training forecast rows, regardless of target availability;
  scale is floored at 1e-8. Values are clipped to [-3, 3], and missing values
  become zero (training median). This follows the approach of
  [Qlib's robust scaler](https://github.com/microsoft/qlib/blob/main/qlib/data/dataset/processor.py),
  with an explicit floor. Repeated history-window observations are not counted
  repeatedly in fitting. Validation/test data never fit preprocessing.
- Targets remain raw close returns from t+1 to t+2. Qlib's GRU benchmark ranks
  labels, but this implementation retains return units for FactorVAE's
  probabilistic decoder. Missing targets are masked only in the posterior,
  training loss and scoring; they never remove stocks from the prior.
- Shared-factor covariance is not included in a joint portfolio risk output;
  current predictions report each stock's marginal risk only.

For the unseen-stock experiment, build a separate cache:

```sh
python -m factorvae.prepare --output data/features20_holdout50 --holdout-size 50
python -m factorvae.train --cache data/features20_holdout50 --output runs/holdout50 --device auto
python -m factorvae.evaluate --cache data/features20_holdout50 --checkpoint runs/holdout50/best.pt --output runs/holdout50_test --split test --heldout-only
```

The selected cohort is excluded from train/validation inputs and scaler
fitting. Test predictions still use the full eligible cross-section; only
scoring is restricted to the cohort. Supported cohort sizes are 50, 100, and
200 from the supplied fixed draw; repeated random draws and five-seed paper
comparisons remain future work. Backtesting is not implemented here.

## Two additional seeds: three total

The selected scope is a partial replication of FactorVAE prediction results
using seeds 42, 0, and 1. The paper reports five seeds; our smaller study will
report three and will not claim to reproduce its five-seed variability.
Baselines, ablations, unseen-stock experiments and backtesting are outside
this reduced scope.

The earlier four-seed queue was stopped before completing its first epoch.
Its files remain under `runs/remaining_seeds`, and interrupted seed 0 is
preserved under `runs/interrupted`. No old queue needs to be restarted.

In two terminal tabs, change to the project directory and run one command
per tab:

```sh
caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 0
caffeinate -i .venv311/bin/python scripts/run_seed_terminal.py 1
```

Each command verifies the reference source/cache hashes, trains with the same
settings as seed 42, and evaluates on CPU. Both processes share the MPS GPU;
concurrent runs are not guaranteed to be faster. Keep the Mac powered with
the lid open. Existing output directories are rejected; there is no mid-run
resume support. Ctrl+C interrupts the run in that terminal.

If sequential execution is preferred instead, use:

```sh
.venv311/bin/python scripts/run_remaining_seeds.py --dry-run
caffeinate -i .venv311/bin/python scripts/run_remaining_seeds.py
```

Do not launch the sequential queue and terminal runs together. Its new status
folder is `runs/remaining_two_seeds`. Both wrappers need the local seed-42
config and feature cache, which are not included in a fresh public clone.

After both terminal runs finish, aggregate all three results:

```sh
.venv311/bin/python scripts/run_remaining_seeds.py --aggregate-only
```

The output is `reports/three_seed_results.json`, containing each seed's
metrics, the mean, and both population and sample standard deviations.
Aggregation rejects missing or inconsistent results and existing reports.
The sequential wrapper runs this aggregation automatically.

Based on the previous run's roughly 14-minute later epochs, two sequential
16-epoch runs would take about 7.5 hours; two 30-epoch runs about 14 hours,
plus startup and evaluation. Concurrent runtime must be measured rather
than inferred by dividing those estimates by two.
