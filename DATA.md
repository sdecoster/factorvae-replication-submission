# FactorVAE data handoff

This package contains the cleaned daily price and volume panel and the sample index for training, validation, and testing. It uses Shanghai and Shenzhen A-shares with historical coverage, including names whose histories ended during the study period. The historical CSI 300 universe is available for the portfolio experiment. Feature construction, scaling, imputation and model fitting are left to the training pipeline.

## Files

| File | Contents |
| --- | --- |
| `bars.parquet` | One valid stock quote per `(instrument, session_id)`. Columns are `date`, `open`, `high`, `low`, `close`, `volume`, `change`, and `factor` plus the join keys. Prices and volume retain the source's adjustment conventions. The extra 100 exchange sessions before training provide warmup for rolling features. |
| `train.parquet` | Forecast windows in 2010–2017. |
| `validation.parquet` | Forecast windows in 2018. |
| `test.parquet` | Forecast windows in 2019–2020. Two additional 2021 bar sessions provide the final test labels. |
| `holdouts.parquet` | A fixed seed-42 draw for Table 2. The first 50, 100, or 200 ranks define the three nested cohorts. |
| `csi300.parquet` | Dated CSI 300 membership and a `bar_available` flag. Includes members without a usable quote. |
| `sessions.parquet` | Complete exchange calendar for the export and the CSI 300 benchmark close. |
| `coverage.json` | Counts by split and source archive checksums. |
| [`scripts/rebuild_market_data.py`](scripts/rebuild_market_data.py) | Rebuilds the files from the pinned source archives. |

Each split file has one row per eligible forecast per instrument. For a row in a split file, join to the same instrument in `bars.parquet` and take bar sessions from the row's `window_start_id` through its `session_id`, inclusive. Sort or group the split rows by `session_id` when batching the cross-section. When building rolling features, reindex by `sessions.session_id` first so an unavailable bar stays a gap even before the 20-day window. Feature fitting uses training data only.

`label_start_date` and `label_end_date` refer to exchange sessions \(t+1\) and \(t+2\). `forward_return` is the ratio of the archived closes minus one. Use those dates and the return only for label handling. A null target leaves the stock in the forecast-day universe. Mask that label out of the posterior encoder and loss in training and out of Rank IC in evaluation. Passing only the names with known forward returns into the history-only predictor would change its cross-section using future availability. The last two forecast sessions of 2017 and 2018 are excluded from their splits because their labels would cross the split boundary.

For Table 2, filter the chosen cohort out of all training and validation inputs, including any preprocessing that pools stocks, before model fitting or checkpoint selection. Use the full eligible test-day cross-section for prediction and compute Rank IC on the held-out cohort with observed labels. Some held-out names may have little or no test coverage because the draw uses only training information. For Table 1, use the complete splits.

The 50-, 100-, and 200-name cohorts contain 50, 98, and 198 names with at least one observed test label, respectively.

For Table 3, use the dated CSI 300 membership, join quotes by session and instrument, and use the benchmark close series in `sessions.parquet`. A missing bar is a no-trade proxy and can also reflect a vendor data gap. The archive provides daily price changes for the documented Qlib price-limit approximation. Record the trade timing, fee settings and price-limit treatment when implementing the strategy.

## Coverage and provenance

Broad-universe eligibility uses 20 consecutive valid exchange sessions through the forecast date. A valid bar has finite positive OHLC and volume with consistent high and low. No missing bar is filled. Eligibility does not use today's listings, future labels, a stock's final observed date, or future survival. These checks remove look-ahead from the panel construction. The archives are retrospective snapshots. Complete historical listing coverage, original vendor vintages, precise delisting payouts, and verified suspension flags are unavailable in this package. Residual vendor coverage and revision bias are possible.

The stock bars use the [pinned Qlib community release](https://github.com/chenditc/investment_data/releases/tag/2026-12-01). It contains all the Yahoo-based archive's in-scope ticker codes, plus 272 instrument histories whose archive intervals overlap the study period. Of those 272, 53 histories end within the study period. This is why the stock bars use the broader source. The [pinned Yahoo-based Qlib v3 archive](https://github.com/SunsetWolf/qlib_dataset/releases/download/v2/qlib_data_cn_1d_v3.zip) supplies CSI 300 membership and the benchmark series. The count comparison describes archive intervals, which are distinct from official listing and delisting dates. The unmodified provider bars are retrospective adjusted series. Avoid using vendor factors, ticker IDs or price scale as stand-alone model features without reviewing what they encode.

To rebuild with Python 3.11 or later, install NumPy and PyArrow and pass the two downloaded archives to the script. Choose an empty output directory. Use a fetch script or source links for repository distribution.

```text
python scripts/rebuild_market_data.py --stocks /path/to/qlib_bin.tar.gz --index /path/to/qlib_data_cn_1d_v3.zip --output /path/to/output
```
