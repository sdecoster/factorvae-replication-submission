# FactorVAE replication status

## Completed full-run evaluation

The existing seed-42 training run was inspected and its selected checkpoint
was evaluated on the full 2019–2020 test split. Source-code hashes and the
feature-cache manifest match the recorded training configuration. No new
training or test-driven hyperparameter tuning was performed for this report.

The run used all 1,942 training days and 241 validation days. It completed
16 epochs of a maximum of 30; epoch 11 had the highest validation Rank IC,
followed by five non-improving epochs, satisfying the patience-5 rule.
The configuration records MPS training; inference was independently rerun on
CPU. Validation Rank IC changed by approximately 2.2e-8 between those runs.

| Evaluation | Days | Rank IC | Rank ICIR |
| --- | ---: | ---: | ---: |
| Validation, selected checkpoint (training log) | 241 | 0.047417 | 0.523256 |
| Validation, reloaded checkpoint on CPU | 241 | 0.047417 | 0.523254 |
| Test, 2019–2020 | 487 | 0.044407 | 0.575757 |
| Test, 2019 | 244 | 0.044357 | 0.627920 |
| Test, 2020 | 243 | 0.044456 | 0.534766 |

The test output contains 1,799,147 stock-day predictions. All are finite and
all marginal standard deviations are positive. The 2,230 rows without labels
remain in the prediction universe and are excluded only from scoring.
An independent pandas rank/correlation calculation reproduces every daily
Rank IC and both aggregate metrics to absolute tolerance 1e-12.

## Comparison with the paper

Table 1 of the [AAAI paper](https://cdn.aaai.org/ojs/20369/20369-13-24382-1-2-20220628.pdf)
reports FactorVAE Rank IC 0.055 (standard deviation 0.004) and Rank ICIR
0.568 (standard deviation 0.044), across five seeds. Our one-run Rank IC is
lower by 0.010593; ICIR is higher by 0.007757. This is a descriptive comparison,
not evidence of statistical equivalence or superiority. The parentheses in
the paper describe variation across seeds, not uncertainty for our run.

The input universe also differs:

| Split | Paper stock count | Our eligible stock count |
| --- | ---: | ---: |
| Training | 3,432 | 3,473 |
| Validation | 3,450 | 3,565 |
| Test | 3,923 | 4,121 |

The supplied handoff uses retrospective Qlib archives with different coverage,
so exact paper numbers cannot be expected from identical date ranges alone.
The data provenance limitations remain as documented in the handoff.

## Fidelity review

Implemented components correspond to the paper's GRU extractor, portfolio
posterior, Gaussian alpha/linear beta decoder, rectified cosine attention
prior, and posterior-to-prior KL. The loss uses an analytic marginal Gaussian
reconstruction likelihood; it does not estimate an expected conditional
log-likelihood by sampling. This interpretation and the unspecified prior-head
parameter sharing need confirmation against author code if available.

Known choices remain unchanged for this evaluated run:

- Strict complete rolling windows, instead of Qlib's partial-window handling.
- The selected Qlib 20-feature list, without confirmation of the authors' revision.
- Robust scaling fit on eligible training forecast rows and raw return labels.
- Configurable H=64, K=10, M=20, KL weight 1, learning rate 0.0002, and
  stabilizing standard-deviation/attention fallbacks rather than verified author settings.

The [first author's publication page](https://www.dythuhu.cn/) links the
FactorVAE paper, but did not provide a FactorVAE code or supplementary-settings
link when checked. That does not establish that no official implementation
exists. No third-party implementation was treated as authoritative.

## Remaining work for the selected scope

The user selected a minimum-scope, three-seed partial replication. Seed 42
is complete. Run seeds 0 and 1 with the fixed configuration, select checkpoints
using validation only, then aggregate all three test results. Report explicitly
that this differs from the paper's five-seed experiment. Do not select seeds
or hyperparameters based on the observed test results.

Baseline retraining, prior-only ablation, held-out-stock experiments and
portfolio backtesting are outside this reduced scope. The data and
implementation differences above still need to be disclosed; this study
cannot claim exact reproduction of the paper.

Because the test split has already been observed, future exploratory changes
should not be presented as fresh, untouched confirmation. Preserve this run
and report as the original experiment.

## Artifacts and reproduction

- Aggregate report: `reports/full_seed42.json` (no raw prices or predictions).
- Model: `runs/full_seed42/best.pt` (local, Git-ignored).
- Test predictions and daily metrics: `runs/full_seed42_test/` (local).
- CPU validation: `runs/full_seed42_validation_cpu/` (local).
- Audit: `.venv311/bin/python scripts/audit_full_run.py`.

The audit requires those local artifacts. To regenerate inference, use the
commands in `TRAINING.md` with fresh output directories; existing outputs are
never overwritten by the evaluator. No extra model-training tests were needed
for this milestone because model/trainer code was unchanged; the executed audit
checks the saved experiment against its actual prediction and source files.
