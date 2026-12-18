# Weekly hog futures and chicken price forecasts

[中文说明](README_CN.md) · [Model index](Code/README.md) · [Metrics](Results/metrics.csv) · [Weekly forecasts](Results/weekly.csv) · [DM tests](Results/dm.csv)

This repository contains the forecasting code, inputs and numerical results for Tables 3–6. Each market has one proposed model and 50 comparators. Two ARIMA benchmarks appear in more than one table, so **104 table entries correspond to 102 unique configurations**. The evaluation uses 201 training weeks, 29 validation weeks and 58 test weeks per market. The [explanation tables and original Figures 04–07](Results/Explainability/README.md) cover group and channel contributions for both proposed models.

**[Download the complete package · v1.1.0 · ZIP, 100.9 MiB](https://github.com/rwty-1557/hog-chicken-forecast/releases/download/v1.1.0/hog-chicken-forecast-v1.1.0.zip)** · [Release and checksum](https://github.com/rwty-1557/hog-chicken-forecast/releases/tag/v1.1.0)

| Goal | Where to start |
| --- | --- |
| Review the proposed model | [Main program](Code/Final_Predict.py) → [Residual forecast](Code/Components/Residual.py) → [ARIMAX](Code/Components/ARIMAX.py) and [Chronos-2](Code/Components/Chronos2.py) |
| Find a comparator | [Table and row index](Code/README.md) · [Model dispatch](Code/Models.py) · [Frozen parameters](Code/config/) |
| Check the reported values | [Reference results](Results/) · [Evaluation](Code/Evaluate.py) · [Workbook export](Code/export_tables.py) |
| Explain the forecasts | [Entry point](Code/Explain.py) · [SHAP, LIME and Shapley regression](Code/Explainability/Attribution.py) · [Figures and tables](Results/Explainability/README.md) |
| Run the models | Extract `hog-chicken-forecast-v1.1.0.zip` from the release and use its `setup_env.cmd`. This source package requires a Python environment. |

**Weights.** GitHub's **Code → Download ZIP**, the automatic **Source code** archives and Git clones omit the Chronos-2 Small weights. To run from a checkout of v1.1.0, copy only `Data/chronos2/model.safetensors` from the extracted release to the same path in the checkout. The repository installer checks the file before installing dependencies. Keep each copy's own `SHA256SUMS`.

## Quick start

1. Install [64-bit Python 3.13](https://www.python.org/downloads/release/python-3133/) and select Add Python to PATH. The reference system runs Windows x64 and Python 3.13.3. Use a short local path outside sync folders and reserve at least 3 GB. macOS and Linux are untested.
2. Double-click `setup_env.cmd`. Initial installation requires internet access unless wheels are available locally. Setup creates `.venv`, installs CPU PyTorch and pinned dependencies, checks the environment and recomputes metrics and DM tests from the supplied forecasts. It then runs two forecast weeks for each proposed model and checks all four predictions. Wait for `Ready`. Inference uses local weights.
3. Double-click `run_forecast.cmd` for one or both markets. Use `run_models.cmd` for market batches or individual IDs. The following CMD examples bypass the menus when run from this directory.

```bat
run_forecast.cmd --target all
run_models.cmd --list
run_models.cmd --row T4-25 T5-07
run_models.cmd --table 3 --target hog
run_models.cmd --target all --jobs 2
```

The last command runs all 102 configurations. One worker is the default. Use two if memory permits. Neural networks are refitted for each week and seed. Total time depends on the computer and convergence. Add `--smoke` for the first two weeks only. Progress includes the current ID, phase, cache counts and output location. Repeating an interrupted command reuses saved weeks or batches.

On the reference machine, a fresh offline installation including checks took about 4 minutes with 211 MiB of wheels already downloaded. The virtual environment used 1.06 GB. Running both proposed models for 58 weeks each with one worker took about 37 seconds with a peak child-process working set of 556 MiB. These times exclude downloads and training the 100 comparators. If the package index times out, see the offline instructions below.

## Explanations for Figures 04–07

After setup, double-click `run_explain.cmd` to recompute the three attribution methods from stored model responses. To rebuild the responses from weekly inputs and the local weights, run `run_explain.cmd --target all --rebuild` in CMD. Both modes verify their results against the frozen tables. See [methods, input order and original figures](Results/Explainability/README.md).

Use `--target hog` or `--target chicken` to select a market. Successful runs print `verified` and save results in `outputs/explainability/replay/` or `outputs/explainability/rebuilt/`. The [frozen explanation settings](Code/config/explainability.json) use the same Python dependencies as the forecasting package.

The ARIMAX panels explain the unscaled weekly change for hog futures and the price level for chicken. Local Chronos-2 values already include the signed correction coefficient. The cases are the weeks of the largest absolute observed price changes in each market. The package includes the approved PNGs and numerical analysis. It does not regenerate the figure artwork.

## Directory and model map

```text
Code/
  Final_Predict.py    Proposed forecast
  Compare.py          Single IDs, tables, markets and batches
  Models.py           Routing from paper IDs to implementations
  Components/         ARIMAX, Chronos-2, residuals, features and training
  Predict/            Individual comparator algorithms
  config/             Eight files for models, runtime and explanations
  Explain.py          Reproduce Figures 04–07 numerically
  Explainability/     Masked forecasts and attribution methods
  setup_env.py        Environment installation and smoke test
  Evaluate.py         Verification, DM tests and workbook export
Data/                 Weekly data, sentiment, validation files, samples and model metadata
Results/              Fixed numerical results
  Explainability/     Weekly, global and local attributions plus the four original PNGs
outputs/              Generated by the programs
```

[Final_Predict.py](Code/Final_Predict.py) calls [Residual.py](Code/Components/Residual.py). [ARIMAX.py](Code/Components/ARIMAX.py) computes the base change and [Chronos2.py](Code/Components/Chronos2.py) forecasts the next residual. Adding the base, inertia and residual contributions to the previous price gives the forecast.

| Paper section | Hog futures | Chicken | Implementation |
| --- | --- | --- | --- |
| Table 3, traditional models | T3-01 to 04, 06 to 09 and T4-01 | T3-10 to 13, 15 to 18 and T5-01 | Algorithm files in [Predict](Code/Predict/) |
| Tables 4 and 5, grouped inputs | T4-01 to 36 | T5-01 to 36 | [Models.py](Code/Models.py) dispatches each group |
| Table 6, price, split and full parallel | T6-01, 02, 13 | T6-07, 08, 14 | [Parallel.py](Code/Predict/Parallel.py) |
| Table 6, literature combination | T6-03 | T6-09 | [WuCombination.py](Code/Predict/WuCombination.py) |
| Table 6, residual hybrids | T6-04, 05 | T6-10, 11 | [Hybrid.py](Code/Predict/Hybrid.py) and Residual.py |
| Table 6, proposed model | T6-06 | T6-12 | Final_Predict.py |

`--table 3` selects 9 rows per market or 18 across both markets. Tables 4 and 5 each contain nine rows per group in the order g0, g0–g1, g0–g2 and g0–g3. Implementations are shared across markets and input groups.

## Checking results

The reference files contain [102 metric rows](Results/metrics.csv), [20,300 weekly predictions across seeds](Results/weekly.csv) and [100 paired comparisons](Results/dm.csv).

| Proposed model | RMSE | MAE | MAPE (%) | DA (%) |
| --- | ---: | ---: | ---: | ---: |
| Hog futures T6-06 | 0.318071 | 0.237848 | 2.041757 | 55.172414 |
| Chicken T6-12 | 0.671201 | 0.467937 | 2.296325 | 79.310345 |

RMSE and MAE use CNY/kg. Metrics are computed for each seed and averaged across seeds. **CSV values for mape, ir_pct and da are percentages.** T6-06 MAPE is 2.041756585 in CSV and 0.02041756585 in Excel, displayed as 2.0418%. IR is 100 × (comparator MAPE − proposed MAPE) / comparator MAPE within a market. Positive gains indicate lower error. Proposed rows have blank IR.

In Table 3, Naive (T3-01 and T3-10) always predicts zero change. Prices changed in all 58 test weeks in each market, so directional accuracy (DA) was 0% for both. A week with no actual change would count as a correct direction under the sign-matching rule.

```bat
.venv\Scripts\activate
python Code\Evaluate.py --hashes --xlsx
python Code\Evaluate.py --smoke
python Code\Evaluate.py --computed
```

- The first Python command verifies listed files, recomputes results from the supplied weekly data and writes reports and `tables_3_6.xlsx` under `outputs/reference_checks/`. Unlisted files such as Thumbs.db, desktop.ini and .DS_Store are ignored.
- `--smoke` checks the two proposed runs in `outputs/smoke/`. The absolute forecast tolerance is 0.0001 CNY/kg. Regenerate them with `run_forecast.cmd --target all --smoke`.
- `--computed` requires at least one complete 58-week forecast. If none exists, it prints a skip message. Reports go to `outputs/computed_checks/`. IR and paired tests require the proposed model and comparator for the same market. Add `--xlsx` after computing all 102 IDs to export fresh results. DM tests average losses across seeds within each week before subtracting the proposed loss from the comparator loss. Reference comparisons use two-sided DM and HAC(4) tests with APE.
- `outputs/forecasts/` contains one CSV per ID, `metrics/`, proposed `*_components.csv` files and a batch summary `last_batch.csv`. Use `set FORECAST_OUTPUT_DIR=outputs/experiment_2` for separate experiments.

## Inputs and parameters

Each market has 288 weeks split into 201 training, 29 validation and 58 test weeks. One-step rolling forecasts cover 2025-06-09 through 2026-07-13. CSV readers can use `encoding="utf-8-sig"`.

| File under [Data](Data/) | Fields and purpose |
| --- | --- |
| `hog/hog_weekly.xlsx` | Sheet1 has headers in row 2 and dates in column 1. The loader reads weekly average hog futures prices, EPC1_H and bPC1_h through bPC4_h, ignoring four trailing blank rows. |
| `chicken/weekly.csv` | week, chicken_price, epc1_c, bpc1_c, bpc2_c, bpc3_c and bpc5_c. |
| `final_sentiment.csv` | Join on week. Map `HFP_FSI_*` to `hfp_fmsi_*` and `CP_FSI_*` to `cp_fmsi_*` using lowercase topic suffixes. |
| `sample/*.csv` | Examples from the first four test weeks in each market. |
| `validation/*_rmse_ranking.csv` | Two validation rankings for Q_Learning.py. |
| `validation/*_family_ranking.csv`, `*_members.csv` | Two files per market for Wu_Weights.py to select distinct model families and recompute combination weights. |
| `chronos2/` | Chronos-2 Small configuration, [model card](Data/chronos2/README.md) and [license](Data/chronos2/LICENSE). The full release includes the weights. |

[data_load.py](Code/data_load.py) uses price history g0, lagged economic variables g1, weekly changes in activity through the previous week g2 and lagged sentiment g3. The g3 model order is `pc sc dc cp dr pr ie ee` for hog futures and `pc sc cp dr pr dc ie ee` for chicken. Select by column name and preserve these orders.

| File in [Code/config](Code/config/) | Key fields |
| --- | --- |
| `hog_final.json`, `chicken_final.json` | order sets ARIMAX orders. window counts weeks, with 0 using the full history. level_share and change_scale control the level and difference branches. base_weight, inertia_weight and chronos_weight govern the three contributions. chronos_context specifies residual history length. |
| `*_comparisons.json` | group is the highest included input group and input_mode selects feature transformations. scale multiplies the forecast change relative to last week. price_anchor set to previous_price centers predictions on last week's price, otherwise the training mean is used. output_shrinkage scales the network offset during inverse standardization and defaults to 1. cap_weeks sets the lookback for clipping predicted changes to the median absolute historical change. |
| `training.json`, `runtime.json`, `q_search.json` | Seeds and training settings, test bounds and computation settings, validation bounds and search parameters, respectively. |
| [`explainability.json`](Code/config/explainability.json) | Reference weeks, ARIMAX replacement span, sentiment mask design, local regression, block bootstrap and replay batch sizes. Keep these fixed to reproduce Figures 04–07. |

Run the optional commands below in the activated environment. Selection writes separate outputs. Forecasting uses frozen parameters.

```bat
python datacreate.py
python Code\Validation.py
python Code\Q_Learning.py --rebuilt
python Code\Wu_Weights.py
```

Data splits and examples go to `outputs/data_exports/`. Validation uses zero-based indices [201, 230).

Both markets use `window=0` (all available history) and `window=52` (the latest 52 weeks). Merging equivalent contexts at zero Chronos weight leaves 108 candidates per window. Both hog futures windows passed, giving 216 candidates. While building the residual history for chicken, the 52-week level ARIMAX fit failed the convergence checks at zero-based index 126. The program excluded the entire window, leaving 108 candidates for `window=0`.

`valid_candidates` records the observed counts in the reference environment. Numerical library or optimizer versions can affect convergence and the counts on a fresh run. Without `--rebuilt`, Q_Learning.py reads the supplied rankings. See `outputs/validation/` and `outputs/selection/`.

## Offline installation

On a connected computer with the same platform and Python version, run the following commands from the package directory. Copy the entire wheel directory to the target machine and use `setup_env.cmd --wheelhouse D:\wheels`. The CPU build is pinned in requirements-torch.txt, which requirements.txt includes alongside the remaining pinned dependencies.

```bat
py -3.13 -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu -r requirements-torch.txt -d D:\wheels
py -3.13 -m pip download --only-binary=:all: -r requirements.txt --find-links D:\wheels -d D:\wheels
```

See [LICENSE](LICENSE) for code, data and third-party terms.
