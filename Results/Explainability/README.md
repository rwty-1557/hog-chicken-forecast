# Explanations for the proposed forecasts

[Source](../../Code/Explain.py) · [Attribution methods](../../Code/Explainability/Attribution.py) · [Model replay](../../Code/Explainability/Coalitions.py) · [Aggregation](../../Code/Explainability/Summary.py) · [中文说明](../../README_CN.md)

The four PNGs below are the approved figures. The programs reproduce the numerical inputs to these figures. They do not redraw the artwork.

| Figure | Scope | Hog futures · T6-06 | Chicken · T6-12 |
| --- | --- | --- | --- |
| [04 · Global explanations](Figures/04_Global_explanations.png) | ARIMAX and Chronos-2, 58 test weeks | [Groups](hog_global.csv) | [Groups](chicken_global.csv) |
| [05 · Local explanations](Figures/05_Local_explanations.png) | Largest absolute observed weekly change | [20 Apr 2026](hog_local.csv) | [16 Feb 2026](chicken_local.csv) |
| [06 · Global channel explanations](Figures/06_Global_channel_explanations.png) | Attention and sentiment, 58 test weeks | [Channels](hog_global.csv) | [Channels](chicken_global.csv) |
| [07 · Local channel explanations](Figures/07_Local_channel_explanations.png) | Same two weeks as Figure 05 | [20 Apr 2026](hog_local.csv) | [16 Feb 2026](chicken_local.csv) |

Filter `branch` to `ARIMAX` or `Chronos` for Figures 04–05, and to `g2` or `g3` for Figures 06–07. The top panels of Figure 05 use the selected week and its three neighbors on each side. Compute the observed change as `actual - previous` from [weekly.csv](../weekly.csv) for the corresponding row ID.

## Reproduce the numbers

From the project root after setup, run one of the following commands in CMD.

```bat
run_explain.cmd
run_explain.cmd --target hog
run_explain.cmd --target all --rebuild
```

- The default recalculates SHAP, LIME, Shapley regression and the intervals from the stored coalition responses. It needs no model inference. With the numerical dependencies already installed, `python Code/Explain.py` also works on the repository copy without weights.
- `--rebuild` regenerates the responses from weekly inputs and local weights, checks them against the frozen responses, then evaluates all explanations. This takes longer. Repeat the command to resume completed batches. Use `--target chicken` for chicken only.
- Each run writes to `outputs/explainability/replay/` or `outputs/explainability/rebuilt/`. The program checks the selected dates, mask counts, response reconstruction and numerical results against the reference files. A successful run prints `verified` for each requested market.

## What the values explain

| Branch | Explained output | Input order, leftmost mask bit first |
| --- | --- | --- |
| ARIMAX | Raw weekly change for hog futures (U / 0.25), raw price level for chicken (previous price + U) | g0 price history, g1 economic input |
| Chronos | Conditional median of the baseline error | g0 baseline-error history, g2 public attention, g3 news sentiment |
| g2 | Residual forecast with other families fixed at observed paths | Hog futures BPC1, BPC2, BPC3, BPC4 · Chicken BPC1, BPC2, BPC3, BPC5 |
| g3 | Residual forecast with other families fixed at observed paths | Hog futures PC, SC, DC, CP, DR, PR, IE, EE · Chicken PC, SC, CP, DR, PR, DC, IE, EE |

Sentiment codes identify price quotation (PC), supply capacity (SC), demand and consumption (DC), cost and profit (CP), disease risk (DR), policy regulation (PR), industrial expectations (IE) and emergency (EE). The CSVs use `HFP_FSI_` and `CP_FSI_`. [data_load.py](../../Code/data_load.py) maps these to the model columns.

**Weekly and global results.** The [hog futures](hog_weekly.csv) and [chicken](chicken_weekly.csv) files report raw responses and attributions before calibration. Global importance normalizes the 58-week mean absolute SHAP or LIME contribution, or the mean explained-variance increment, within each method, market and branch. Figure 04 uses 10,000 circular block bootstrap samples of four-week blocks with seed 271832. The 2.5th and 97.5th percentiles are confidence limits for the shares. Figure 06 has no interval bars.

**Local results.** Select the largest absolute observed weekly change in each market over the 58 test weeks. The local CSVs already multiply Chronos-2 SHAP and LIME values by the signed correction coefficient (−0.75 for hog futures, +0.75 for chicken). ARIMAX stays on its raw scale. Do not apply the coefficient twice or add the two panels. The percentages in parentheses are normalized Shapley regression shares. SHAP values sum to the prediction minus the reference response within each panel.

## Frozen settings

[explainability.json](../../Code/config/explainability.json) contains the numerical protocol. Keep the supplied settings for verification. The two lists of reference indices are zero-based. `sentiment_pairs_by_size` gives the number of sampled pairs at sizes 1 through 4. The empty and full masks add one more pair. `group_batch` and `channel_batch` set the number of tasks per checkpoint. The actual Chronos-2 inference batch size is defined in [runtime.json](../../Code/config/runtime.json).

## Response design

The [hog futures](hog_coalitions.csv) and [chicken](chicken_coalitions.csv) files contain 11,332 rows each. Read `mask` as a decimal integer and convert it to a zero-padded binary string of width 2, 3, 4 or 8, respectively. A one retains an observed input path and a zero substitutes a reference path. The six group reference indices are 202, 207, 212, 217, 222 and 227. Channel explanations use 207 and 222. All indices are zero-based and precede the test period.

ARIMAX coefficients remain fixed within each forecast origin when filtering substituted paths. The most recent 52 observations are replaced and the chicken reference price path is aligned to the last observed level. Chronos-2 uses the market-specific residual context. Responses are averaged over reference weeks for each mask.

The group analyses enumerate all 4 and 8 masks. Attention uses all 16. Global sentiment uses 42 complementary masks (seed 37153) and constrained Kernel SHAP. Local sentiment enumerates all 256 masks, so its estimates may differ from the sampled weekly row for the same date. The local linear fit uses a Gaussian weight on the fraction of replaced inputs (bandwidth 0.75) and ridge penalty 0.000001. Shapley regression allocates weighted R² over feature subsets. These calculations use NumPy directly.

For stored responses the numerical check uses absolute tolerance 1e-8. A fresh inference run allows 1e-4 in response and contribution values and 0.01 percentage points in shares and interval endpoints. Dates, labels and mask counts must agree exactly.
