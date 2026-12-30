# Numerical results

[Forecasting overview](Figures/00_Forecasting_overview.png) shows the three learned decisions and their use in weekly forecasts.

## Appendix C

[order_comparison.csv](order_comparison.csv) contains three candidate orders per market. Run `python Code\Order_Check.py` from the package root to reproduce it and obtain the 32 training fits in `outputs/validation/order_screen.csv`.

| Fields | Interpretation |
| --- | --- |
| `AIC`, `BIC` | Training criteria under stationary and invertible dynamics after one difference. Lower is better within each market. |
| `LB10_p`, `LB20_p` | Ljung–Box p-values at lags 10 and 20 for standardized training innovations under the rolling forecast specification. |
| `rolling_root_passes` | Number of validation origins with all AR and MA roots outside the unit circle. |
| `base_MAPE_pct`, `base_J` | Unadjusted one-step ARIMAX error and weighted validation loss, in percentage points. |
| `hybrid_J`, `selected` | Corrected validation loss before applying the news bound and the order retained by the outer comparison. |
| `enumeration_J` | Minimum stage 2 loss from enumeration at fixed stage 1 settings, used for verification. |

## Forecasts and comparisons

- [metrics.csv](metrics.csv) gives 102 distinct IDs. Each market has one proposed model and 50 comparators. A reused ARIMA entry in each market gives 104 appearances. RMSE and MAE are in CNY/kg. MAPE, DA and IR are percentages. Naive has zero direction accuracy because it forecasts no change and observed prices change every test week.
- [weekly.csv](weekly.csv) contains 20,300 records with row ID, seed, target date, observed price, forecast and previous price. Compute each seed's metrics first and average across seeds.
- [dm.csv](dm.csv) includes improvement rates and two-sided p-values at lag zero and Bartlett HAC with four lags. Average weekly losses across seeds before pairing. The paper reports chicken only.
- [Chicken](chicken_validation.csv) and [hog](hog_validation.csv) store uncapped validation forecasts for masks 0–255. Mask 0 excludes all news. These forecasts check the grid for the retained order and rule before final topic selection. The three-stage learning and enumeration reports are described in [Audit outputs](../Code/README.md#audit-outputs).
- [Explainability](Explainability/README.md) contains responses, local and global summaries and figures. Use UTF-8-SIG for CSV files with optional byte order marks.
