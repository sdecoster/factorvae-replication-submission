# Matched comparison results

All completed comparison runs used the same feature cache, validation-based
checkpoint selection, and 487 test days in 2019–2020. Rank IC is the mean daily
Spearman correlation with realized forward returns. Rank ICIR divides that mean
by the daily standard deviation. For five-seed runs, the table shows the mean
and sample standard deviation across seeds 42, 0, 1, 2, and 3.

| Experiment | Completed seeds | Test Rank IC | Test Rank ICIR |
| --- | --- | ---: | ---: |
| [Full FactorVAE reference](../full_seed42.json) | 42 | 0.04441 | 0.57576 |
| [GRU, raw-return targets](five_seed_comparisons.json) | 42, 0, 1, 2, 3 | 0.03539 ± 0.01108 | 0.28748 ± 0.04497 |
| [FactorVAE-prior](five_seed_comparisons.json) | 42, 0, 1, 2, 3 | 0.04542 ± 0.00706 | 0.45299 ± 0.06305 |
| [GRU, rank-normalized targets](gru_rank_five_seed_audit.json) | 42, 0, 1, 2, 3 | 0.06561 ± 0.00188 | 0.73719 ± 0.05208 |
| [SFM, raw-return targets](sfm_five_seed_audit.json) | 42 | 0.02403 | 0.40371 |
| [SFM, raw-return targets](sfm_five_seed_audit.json) | 0 | 0.01345 | 0.22525 |

The paired GRU test changed only the training targets to within-day percentile
ranks, centered and scaled by 3.46. Validation and test scores continued to use
raw realized returns. In the [seed-0 leakage audit](gru_rank_leakage_audit.json),
erasing test labels left predictions unchanged on the four replayed days.
Permuting test targets yielded a Rank IC of −0.00096 across all 487 days. The
five-seed follow-up reused that test period, so it establishes consistency
across seeds on this split.

SFM seed 1 reached epoch 6, with its best validation score at epoch 5.
Seeds 2 and 3 never started. The [timing probe](sfm_cuda_timing.json) estimated
103 seconds per full epoch on a Tesla T4. The two completed SFM fits took
34.1 and 25.0 minutes, respectively.

This directory contains per-seed configuration, training history, validation
series, and test metrics where available. The private local backup at
`runs/colab-backup/` also contains the stock-level predictions, model
checkpoints, and logs.
