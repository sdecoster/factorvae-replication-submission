# FactorVAE project summary

Last updated: December 5, 2026 (America/New_York).
This is a snapshot; inspect the run files and live processes before treating
training progress as current.

## Objective and agreed scope

This repository is an independent PyTorch replication of Yitong Duan, Lei
Wang, Qizhong Zhang and Jian Li's AAAI 2022 paper, **FactorVAE: A Probabilistic
Dynamic Factor Model Based on Variational Autoencoder for Predicting
Cross-Sectional Stock Returns**. It is not the authors' official implementation.

The user chose the minimum scope: FactorVAE's return-prediction experiment
with **three seeds total: 42, 0, and 1**. Seed 42 is complete. Seeds 0 and 1
have been started in the local workspace. The final deliverable is the
per-seed and mean/standard-deviation Rank IC and Rank ICIR, with explicit
replication limitations. The paper reports five seeds, so our result must be
described as a three-seed partial replication.

Baseline retraining, the prior-only ablation, 50/100/200 unseen-stock
experiments, and CSI300 portfolio backtests are outside the selected scope.
Their absence is intentional, not a claim that the entire paper is reproduced.

Public repository: <https://github.com/arshdeep11112000/factorvae-replication>.
Default branch: `main`.

## How the project reached this point

1. The workspace initially contained the paper PDF and a prepared data archive.
2. Implemented the model, synthetic optimization check, and model tests.
3. Built the selected 20-feature Alpha158 pipeline, training-only preprocessing,
   daily batches, trainer, evaluation, and leakage/missing-data tests.
4. Ran a two-epoch real-data pilot on 20 training and 10 validation days.
5. Published source and documentation in commit `667471d`.
6. Found an existing full seed-42 run, verified its code/cache provenance, and
   evaluated the selected checkpoint on the entire test set. Independently
   reproduced its metrics from saved predictions.
7. Initially queued four extra seeds (0–3), then stopped that queue at the user's
   request before its first epoch finished. Preserved the interrupted output.
8. Prepared commands for independent terminal processes. The user then reduced
   the plan to only two extra seeds (0 and 1).
9. Published the full-run report, launchers, aggregation, and three-seed scope
   in commit `3f8234a`. All 16 tests passed at that point.
10. Added this summary and `CODEX.md` as a detailed continuation handoff.

## Current run snapshot

| Run | Observed state at this update | Use |
| --- | --- | --- |
| `runs/pilot` | Complete, 2 limited epochs | Pipeline execution check only |
| `runs/full_seed42` | 16 full epochs; best checkpoint at epoch 11 | First final experiment |
| `runs/full_seed42_test` | Complete, 487 test days | Final seed-42 test metrics |
| `runs/full_seed42_validation_cpu` | Complete, 241 days | Checkpoint reload/device check |
| `runs/full_seed0` | Live terminal trainer verified on MPS; no epoch history yet | Additional experiment |
| `runs/full_seed1` | Live terminal trainer verified on MPS; no epoch history yet | Additional experiment |
| `runs/remaining_seeds` | Old sequential queue explicitly stopped | Historical status/logs only |
| `runs/interrupted/full_seed0_20261205T154153Z` | Preserved interrupted attempt, config only | Not a completed seed |

No aggregate three-seed result exists yet. A config file alone is not evidence
that a run is still alive or that an epoch completed. Terminal jobs do not
update the old queue's `status.json`. Check their terminals/processes and
`history.json` instead. Do not start duplicate jobs for seeds with active runs.

## Model and loss

Input is one complete daily stock cross-section, shaped `[N, T, C]`, with
`T=20`, `C=20`, and variable stock count `N`.

- Feature extractor: linear projection, LeakyReLU, one GRU layer; use the last
  hidden state for each stock (paper equation 4).
- Posterior encoder: portfolio logits normalized over stocks; weighted future
  returns form portfolio returns, which map to independent Gaussian factors
  (equations 6–8). It is used only in training.
- Prior predictor: a learned query and separate key/value weights per factor;
  rectified cosine attention pools stock features. A shared distribution MLP
  produces factor means and scales (equations 14–16).
- Decoder: Gaussian idiosyncratic return (alpha) plus linear factor exposures
  (beta). Marginal mean is `mu_alpha + beta @ mu_z`; marginal variance is
  `sigma_alpha² + beta² @ sigma_z²` (equation 12).
- Training loss: mean marginal Gaussian negative log likelihood over observed
  labels plus factor-summed `KL(posterior || prior)` with configurable weight.
  It uses the analytic marginal reconstruction distribution, not sampled
  factors or a Monte Carlo expected conditional log likelihood.
- Inference: prior and decoder only, with no forward-return argument.
- Numerical choices: Softplus scales plus `1e-5`, and uniform attention when
  every rectified cosine score in a head is zero.

A batch must contain the entire day's eligible cross-section. Splitting stocks
into independent mini-batches changes portfolio pooling and market attention.
Missing labels are masked from posterior portfolios, loss, and scoring, but
never remove stocks from the history-only prior. All-missing training days
are skipped by the trainer. Returned distributions are stock marginals;
independent draws from them are not joint portfolio-risk scenarios.

## Data and preprocessing

The local `factorvae_data_handoff.zip` contains bars, sessions, split indices,
held-out cohorts, historical CSI300 membership, coverage audit, and a rebuild
script. It is extracted to `data/factorvae_data/`. The public repository does
not distribute that archive or raw market data.

The handoff uses historical Shanghai/Shenzhen A-share coverage and the target
`close[t+2] / close[t+1] - 1`. Eligible inputs have 20 consecutive valid exchange
sessions through forecast day `t`. Missing targets remain null. The last two
forecast days of training/validation are purged to keep targets within splits.

| Split | Forecast period | Days | Stock-day rows | Observed labels | Unique eligible stocks |
| --- | --- | ---: | ---: | ---: | ---: |
| Train | 2010-01-04 to 2017-12-27 | 1,942 | 4,042,459 | 3,993,219 | 3,473 |
| Validation | 2018-01-02 to 2018-12-26 | 241 | 783,821 | 781,845 | 3,565 |
| Test | 2019-01-02 to 2020-12-31 | 487 | 1,799,147 | 1,796,917 | 4,121 |

The disk-backed feature array is `[4204, 2776, 20]` float32, about 0.93 GB,
covering all instruments and calendar sessions including warmup. The cache is
`data/features20/`; its manifest is written last to mark successful completion.
It stores source hashes, feature order, stock IDs, split counts, and scaler hash.

Feature order:

```text
RESI5 WVMA5 RSQR5 KLEN RSQR10 CORR5 CORD5 CORR10 ROC60 RESI10
VSTD5 RSQR60 CORR60 WVMA60 STD5 RSQR20 CORD60 CORD10 CORR20 KLOW
```

The list comes from Qlib's GRU Alpha158 configuration. Feature calculations
use OHLCV only: rolling regression residual/R-squared, candle shape, lagged
price ratios, volatility, price/log-volume correlations, ratio correlations,
and volume-weighted absolute-return variability.

Each stock is reindexed to the exchange calendar before calculation. No bars
are forward-filled or backfilled. Complete rolling windows are required,
which differs from Qlib's partial-window behavior. A 60-day feature can be
missing even when the 20-day model input is eligible. Constant/undefined
correlations remain missing until preprocessing.

Scaling uses unique eligible training forecast rows, independent of label
availability: subtract feature median, divide by `max(1.4826 * MAD, 1e-8)`,
clip to `[-3,3]`, then fill missing values with zero (the training median).
Validation/test rows never fit preprocessing. Repeated history windows do
not repeatedly weight the scaler. Labels stay in raw return units.

For optional holdout caches, held-out names are excluded from training,
validation and pooled scaler fitting. Their test predictions still use the
full eligible test cross-section. Those experiments have not been run.

The data source is a retrospective Qlib community archive with historical
coverage and adjustment conventions that differ from the paper's original
Yahoo dataset. Original vendor vintages, full listing/delisting history,
precise delisting payouts, and verified suspension flags are unavailable.
Coverage/revision bias remains possible; there is no claim of exact data parity.

## Frozen training configuration

| Setting | Value |
| --- | --- |
| Input features / sequence length | 20 / 20 |
| Hidden size / GRU layers | 64 / 1 |
| Factors / posterior portfolios | 10 / 20 |
| LeakyReLU negative slope | 0.01 |
| KL weight / minimum scale offset | 1 / 1e-5 |
| Optimizer / learning rate | Adam / 0.0002 |
| Gradient norm clip | 1 |
| Maximum epochs / patience | 30 / 5 |
| Batch | Full daily cross-section |
| Day order | Shuffled each epoch from seed + epoch |
| Checkpoint criterion | Highest mean validation Rank IC |
| CPU threads | 2 |
| Training device for completed/current experiments | MPS |
| Final evaluation device | CPU |

These are documented project settings, not verified author hyperparameters.
The trainer saves the best checkpoint, not a resumable latest-state checkpoint.
It starts fresh runs and rejects existing output directories.

## Completed results

The pilot's training loss fell from 0.6830 to 0.4450. Its best validation Rank
IC was -0.008747 over only 10 days; it is not included in final results.

Seed 42 completed 16 epochs and selected epoch 11, followed by five epochs
without improvement. Source/cache hashes match its saved configuration.

| Evaluation | Days | Rank IC | Rank ICIR |
| --- | ---: | ---: | ---: |
| Validation at checkpoint selection | 241 | 0.0474167362 | 0.5232556447 |
| Validation reloaded on CPU | 241 | 0.0474167143 | 0.5232537281 |
| Test, 2019–2020 | 487 | 0.0444066945 | 0.5757574921 |
| Test, 2019 | 244 | 0.0443571963 | 0.6279204538 |
| Test, 2020 | 243 | 0.0444563965 | 0.5347657010 |

There are 1,799,147 finite test predictions with positive marginal standard
deviations. The 2,230 unlabeled rows remain in the prediction universe.
Independent pandas ranking/correlation reproduced every daily IC and both
aggregates to absolute tolerance `1e-12`. CPU validation Rank IC differs from
the recorded MPS selection value by about `2.2e-8`.

Rank IC is the per-day Spearman correlation, using average ranks for ties.
Rank ICIR is mean daily IC divided by its population standard deviation,
without annualization. Constant or insufficient cross-sections are unscorable,
not assigned zero. Across-seed aggregation reports both population and sample
standard deviations; the main `std` field uses `ddof=0`.

Paper Table 1 reports five-seed FactorVAE Rank IC **0.055 ± 0.004** and Rank
ICIR **0.568 ± 0.044**. Our one-run IC is lower by 0.010593; its ICIR is higher
by 0.007757. This comparison does not establish equivalence or superiority.
Paper stock counts are 3,432 / 3,450 / 3,923, differing from our split counts.

## Fidelity limits and final interpretation

Remaining uncertainties include the exact author feature revision, training
settings, preprocessing population, rolling-window policy, prior-head sharing,
and reconstruction-loss interpretation. Stabilizing fallbacks and scale
floors are explicit implementation choices. The author's publication page
was previously checked and linked the paper without a FactorVAE code link;
that is not proof no official code exists.

The test split has now been observed. Keep seeds/configuration fixed. If
future exploratory changes use its results, disclose that rather than calling
those results fresh untouched confirmation. Three seeds quantify some
initialization variability but do not reproduce the paper's five-seed protocol.

## Runtime, device, and execution decisions

The default Python 3.13 environment could not resolve a compatible PyTorch
wheel. The working local interpreter is `.venv311/bin/python`, Python 3.11
with PyTorch 2.2.2 and NumPy 1.26.4, reusing installed site packages.

The process environment reports x86_64. Sandboxed checks reported MPS false,
while the host check reported MPS true and the completed/current configurations
record MPS. Do not infer actual GPU availability solely from architecture or
sandbox checks. CUDA is supported by code but not tested here.

The completed run recorded 31,943 seconds (~8.87 hours), including an unusually
slow first epoch (~5.22 hours). Later epochs had median duration ~844 seconds.
At that later rate two 16-epoch runs are ~7.5 hours sequentially, or ~14 hours
if both reach 30 epochs, plus overhead. Concurrent runs share one MPS device;
their runtime is not reliably half the sequential estimate. The cause of the
slow initial epoch was not established.

The user prefers independent terminal processes rather than the stopped
background queue. `caffeinate -i` prevents idle sleep, but does not promise
execution through lid closure, shutdown, or restart. There is no hosted job
or notification service. Inspect current jobs before launching anything.

## Files, tests, and publishing boundary

See the [submission README](README.md) for current scope and runnable commands.
[TRAINING.md](TRAINING.md) is the original execution guide;
[REPLICATION_STATUS.md](REPLICATION_STATUS.md) is the experiment comparison;
[reports/full_seed42.json](reports/full_seed42.json) contains exact aggregates.

Last executed suite: **16 tests passed**. It covers model gradients/masking,
history-only inference, permutation behavior, decoder variance, numerical
edge cases, feature causality/formulas/calendar gaps, preprocessing isolation,
holdout behavior, and three-seed aggregation/rejection of partial training.

Git contains source, tests, documentation and aggregate metrics. It excludes
PDF/ZIP files, `data/`, `runs/`, virtual environments, caches, checkpoints,
credentials and local agent configuration. A fresh clone can run tests and
the synthetic smoke check, but cannot train on the real dataset without the
handoff archive/cache. Seed wrappers additionally need seed 42's local config.
No redistribution license has been added to the repository.

## Sources

- [AAAI paper](https://cdn.aaai.org/ojs/20369/20369-13-24382-1-2-20220628.pdf).
- [Qlib GRU feature selection](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/GRU/workflow_config_gru_Alpha158.yaml).
- [Qlib feature definitions](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py).
- [Qlib preprocessing](https://github.com/microsoft/qlib/blob/main/qlib/data/dataset/processor.py).
- [Author publication page](https://www.dythuhu.cn/).
- Local data handoff: `data/factorvae_data/README.md`, `HANDOFF.md`, `coverage.json`.

These are the sources used during implementation/review; upstream `main`
links can change. Recorded local source and data hashes identify our evaluated
implementation and archive inputs.
