# Model index for Tables 3–6

[Overview](../README.md) · [中文说明](../README_CN.md) · [Metrics by row](../Results/metrics.csv) · [Weekly forecasts](../Results/weekly.csv) · [Paired tests](../Results/dm.csv)

Use `row_id` to match a run to its results. [Compare.py](Compare.py) selects the rows, [Models.py](Models.py) dispatches the comparators and [Execution.py](Execution.py) writes the forecasts. Each link below opens the implementation for that row.

## Proposed model

| Market | ID | Frozen parameters |
| --- | --- | --- |
| Hog futures | T6-06 | [hog_final.json](config/hog_final.json) |
| Chicken | T6-12 | [chicken_final.json](config/chicken_final.json) |

[Final_Predict.py](Final_Predict.py) calls [Residual.py](Components/Residual.py). The latter combines the base price change from [ARIMAX.py](Components/ARIMAX.py), price inertia and a forecast of past errors from [Chronos2.py](Components/Chronos2.py).

## Table 3 · Traditional forecasts

| Hog futures | Chicken | Algorithm |
| --- | --- | --- |
| T3-01 | T3-10 | [Naive](Predict/Naive.py) |
| T3-02 | T3-11 | [Seasonal Naive](Predict/SeasonalNaive.py) |
| T3-03 | T3-12 | [Random Forest](Predict/RandomForest.py) |
| T3-04 | T3-13 | [Ridge](Predict/Ridge.py) |
| T4-01 | T5-01 | [ARIMA](Predict/ARIMA.py) |
| T3-06 | T3-15 | [BPNN](Predict/BPNN.py) |
| T3-07 | T3-16 | [SVR](Predict/SVR.py) |
| T3-08 | T3-17 | [KELM](Predict/KELM.py) |
| T3-09 | T3-18 | [PSOKELM](Predict/PSOKELM.py) |

The fifth row for each market reuses the ARIMA run from the next two tables. Select `T4-01` and `T5-01` for these two rows. This reuse accounts for 104 table entries across 102 unique runs.

## Tables 4 and 5 · Input groups

Each number below is the two-digit suffix of an ID. Use `T4-` for hog futures and `T5-` for chicken. For example, the DLinear model with inputs g0–g2 is `T4-24` for hog futures and `T5-24` for chicken.

| Algorithm | g0 | g0–g1 | g0–g2 | g0–g3 |
| --- | --- | --- | --- | --- |
| [ARIMA](Predict/ARIMA.py) | 01 | — | — | — |
| [ARIMAX](Components/ARIMAX.py) | — | 10 | 19 | 28 |
| [LSTM](Predict/LSTM.py) | 02 | 11 | 20 | 29 |
| [BiLSTM](Predict/BiLSTM.py) | 03 | 12 | 21 | 30 |
| [TCN](Predict/TCN.py) | 04 | 13 | 22 | 31 |
| [Transformer](Predict/Transformer.py) | 05 | 14 | 23 | 32 |
| [DLinear](Predict/DLinear.py) | 06 | 15 | 24 | 33 |
| [PatchTST](Predict/PatchTST.py) | 07 | 16 | 25 | 34 |
| [iTransformer](Predict/iTransformer.py) | 08 | 17 | 26 | 35 |
| [Chronos-2](Predict/ChronosDirect.py) | 09 | 18 | 27 | 36 |

[Features.py](Components/Features.py) constructs the model inputs. [Training.py](Components/Training.py) handles the neural networks. See the [shared training settings](config/training.json) and the market-specific configurations for [hog futures](config/hog_comparisons.json) and [chicken](config/chicken_comparisons.json).

## Table 6 · Comparators

| Hog futures | Chicken | Model | Implementation |
| --- | --- | --- | --- |
| T6-01 | T6-07 | Price parallel | [Parallel.py](Predict/Parallel.py) |
| T6-02 | T6-08 | Split parallel | [Parallel.py](Predict/Parallel.py) |
| T6-03 | T6-09 | Wu combination | [WuCombination.py](Predict/WuCombination.py) · [Wu_Weights.py](Wu_Weights.py) |
| T6-04 | T6-10 | Price hybrid | [Hybrid.py](Predict/Hybrid.py) |
| T6-05 | T6-11 | Exogenous hybrid | [Hog futures](Predict/Hybrid.py) · [Chicken](Components/Residual.py) |
| T6-13 | T6-14 | Full parallel | [Parallel.py](Predict/Parallel.py) |

## Validation and evaluation

- [data_load.py](data_load.py) reads the weekly inputs. [runtime.json](config/runtime.json) defines the test dates and rolling forecast settings.
- [Validation.py](Validation.py) rebuilds the rankings used by [Q_Learning.py](Q_Learning.py). See [q_search.json](config/q_search.json) for the validation interval and candidate grid.
- [Evaluate.py](Evaluate.py) checks the weekly forecasts, metrics and paired tests. [export_tables.py](export_tables.py) writes the Excel workbook.


## Explanations for T6-06 and T6-12

[explainability.json](config/explainability.json) fixes the reference weeks, mask counts, local regression and bootstrap settings. [Explain.py](Explain.py) checks both markets against their 58-week forecasts. [Coalitions.py](Explainability/Coalitions.py) replays the fitted models, [Attribution.py](Explainability/Attribution.py) computes the three attribution methods and [Summary.py](Explainability/Summary.py) produces global and local results. See [Figures 04–07 and their numerical inputs](../Results/Explainability/README.md).
