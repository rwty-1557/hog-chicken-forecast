# Model index for Tables 3–6

[Overview](../README.md) · [Metrics by row](../Results/metrics.csv) · [Weekly forecasts](../Results/weekly.csv) · [Paired tests](../Results/dm.csv)

[News extraction](News/README.md) checks both weekly series using the [chicken](News/chicken_sentiment.py) and [hog](News/hog_sentiment.py) scoring scripts. [Data loading](data_load.py) maps weekly fields to lagged model inputs.

Use `row_id` to match a run to its results. [Compare.py](Compare.py) selects the rows, [Models.py](Models.py) dispatches the comparators and [Execution.py](Execution.py) writes the forecasts. Each link below opens the implementation for that row.

## Read or run a single algorithm

The 21 files in [Predict](Predict/) cover all 100 comparison rows. Each starts with the supported paper IDs and an example. Look up a model below, then run its file from the project root in the activated environment. For example, the following checks a five-seed, two-week LSTM run.

```bat
python Code\Predict\LSTM.py --row T5-02 --smoke
python Code\Evaluate.py --smoke --row T5-02
```

[Compare.py](Compare.py) and the individual commands both execute the algorithm's `forecast` function. The [shared runner](Execution.py) reads [model-ready splits](../Data/README.md), obtains the row settings and saves weekly paths. [checkpoints.py](checkpoints.py) handles row locks and atomic checkpoint writes. [settings.py](settings.py) defines paths, split boundaries, thread settings and scoring. Each algorithm file contains its own prediction logic. Combination files call their constituent models.

| Start from | What to inspect | Parameter source |
| --- | --- | --- |
| [LSTM](Predict/LSTM.py), [BiLSTM](Predict/BiLSTM.py), [TCN](Predict/TCN.py), [Transformer](Predict/Transformer.py), [DLinear](Predict/DLinear.py), [PatchTST](Predict/PatchTST.py), [iTransformer](Predict/iTransformer.py) | Network definition and forward pass, history-only scaling, rolling windows, chronological early stopping, refit, price recovery, calibration and seeds | `grouped → row ID → training` and `training.json → architecture` |
| [RandomForest](Predict/RandomForest.py), [Ridge](Predict/Ridge.py), [SVR](Predict/SVR.py) | Price lags, training subset, query transformation, estimator fit and rolling predictions | `univariate → model name` and `training.json` |
| [KELM](Predict/KELM.py), [PSOKELM](Predict/PSOKELM.py), [BPNN](Predict/BPNN.py) | Kernel solution and inner search, or independent feedforward weights and joint fitting | `univariate`, `training.json → pso` or `bpnn` |
| [ARIMA](Predict/ARIMA.py), [ARIMAX](Predict/ARIMAX.py), [Chronos2](Predict/Chronos2.py) | State-space model and optimizer checks, or context formation, known covariates and median inference | `common_order`, `runtime.json`, grouped and final settings |
| [Parallel](Predict/Parallel.py), [Hybrid](Predict/Hybrid.py), [WuCombination](Predict/WuCombination.py) | Branch inputs and weighted combination, error correction or member averaging | `combination` in the market file |

The original experiment uses PyTorch layers, scikit-learn estimators, statsmodels fitting and the Chronos-2 pipeline. These dependencies are pinned in [requirements.txt](../requirements.txt). Project code defines the rolling experiment and model specifications. Inputs for combinations come from model runs. The archived [reference forecasts](../Results/weekly.csv) are used for evaluation.

## Proposed model

| Market | ID | Frozen parameters |
| --- | --- | --- |
| Chicken | T6-12 | [chicken_final.json](config/chicken_final.json) |
| Hog futures | T6-06 | [hog_final.json](config/hog_final.json) |

[Final_Predict.py](Final_Predict.py) fits the benchmark, forecasts realized errors and limits the incremental news effect. Market JSON files freeze order, s, context, rule, mask, zero-based indices and relative cap.

## Table 3 · Traditional forecasts

| Chicken | Hog futures | Algorithm |
| --- | --- | --- |
| T3-10 | T3-01 | [Naive](Predict/Naive.py) |
| T3-11 | T3-02 | [Seasonal Naive](Predict/SeasonalNaive.py) |
| T3-12 | T3-03 | [Random Forest](Predict/RandomForest.py) |
| T3-13 | T3-04 | [Ridge](Predict/Ridge.py) |
| T5-01 | T4-01 | [ARIMA](Predict/ARIMA.py) |
| T3-15 | T3-06 | [BPNN](Predict/BPNN.py) |
| T3-16 | T3-07 | [SVR](Predict/SVR.py) |
| T3-17 | T3-08 | [KELM](Predict/KELM.py) |
| T3-18 | T3-09 | [PSOKELM](Predict/PSOKELM.py) |

The fifth row for each market reuses the ARIMA run from the next two tables. Select `T5-01` and `T4-01` for these two rows. This reuse accounts for 104 table entries across 102 unique runs.

## Tables 4 and 5 · Input groups

Table 4 contains T5 IDs for chicken. Table 5 contains T4 IDs for hog futures.

Each number below is the two-digit suffix of an ID. Use `T5-` for chicken and `T4-` for hog futures. For example, the DLinear model with inputs g0–g2 is `T5-24` for chicken and `T4-24` for hog futures.

| Algorithm | g0 | g0–g1 | g0–g2 | g0–g3 |
| --- | --- | --- | --- | --- |
| [ARIMA](Predict/ARIMA.py) | 01 | — | — | — |
| [ARIMAX](Predict/ARIMAX.py) | — | 10 | 19 | 28 |
| [LSTM](Predict/LSTM.py) | 02 | 11 | 20 | 29 |
| [BiLSTM](Predict/BiLSTM.py) | 03 | 12 | 21 | 30 |
| [TCN](Predict/TCN.py) | 04 | 13 | 22 | 31 |
| [Transformer](Predict/Transformer.py) | 05 | 14 | 23 | 32 |
| [DLinear](Predict/DLinear.py) | 06 | 15 | 24 | 33 |
| [PatchTST](Predict/PatchTST.py) | 07 | 16 | 25 | 34 |
| [iTransformer](Predict/iTransformer.py) | 08 | 17 | 26 | 35 |
| [Chronos-2](Predict/Chronos2.py) | 09 | 18 | 27 | 36 |

[Features.py](Features.py) selects the input groups and optional transformations. Training and refitting take place in each network file. See the [shared training settings](config/training.json) and the market-specific configurations for [chicken](config/chicken_comparisons.json) and [hog futures](config/hog_comparisons.json).

## Table 6 · Comparators

| Chicken | Hog futures | Model | Implementation |
| --- | --- | --- | --- |
| T6-07 | T6-01 | Price parallel | [Parallel.py](Predict/Parallel.py) |
| T6-08 | T6-02 | Split parallel | [Parallel.py](Predict/Parallel.py) |
| T6-09 | T6-03 | Wu combination | [WuCombination.py](Predict/WuCombination.py) · [Wu_Weights.py](Wu_Weights.py) |
| T6-10 | T6-04 | Price hybrid | [Hybrid.py](Predict/Hybrid.py) |
| T6-11 | T6-05 | Exogenous hybrid | [Hybrid.py](Predict/Hybrid.py) |
| T6-14 | T6-13 | Full parallel | [Parallel.py](Predict/Parallel.py) |

## Validation and evaluation

- [News extraction](News/README.md) is independent of the weekly forecasts. [datacreate.py](../datacreate.py) checks that the [eight weekly tables](../Data/02_intermediate/weekly/) reproduce all six final splits. See the [field guide](../Data/02_intermediate/weekly/00_field_guide.csv) for column names and units.
- [setup_env.py](setup_env.py) checks the weights, creates the environment, verifies the inputs and reference results, and tests the two proposed models.

- [data_load.py](data_load.py) reads the weekly inputs. [runtime.json](config/runtime.json) defines the test dates and rolling forecast settings.
- [Validation.py](Validation.py) calls [Search_Inputs.py](Search_Inputs.py) and [Q_Learning.py](Q_Learning.py) to learn and audit the three decisions. The [Q settings](config/q_search.json) specify budget, seeds, weight and exploration. Each comparisons file contains a frozen section with per-ID overrides and output scales. [Models.py](Models.py) applies them to component defaults.
- [Evaluate.py](Evaluate.py) checks the weekly forecasts, metrics and paired tests. [export_tables.py](export_tables.py) writes the Excel workbook.


## Explanations for T6-06 and T6-12

[explainability.json](config/explainability.json) fixes the reference weeks, mask counts, local regression and bootstrap settings. [Explain.py](Explain.py) checks both markets against their 58-week forecasts. [Coalitions.py](Explainability/Coalitions.py) replays the fitted models, [Attribution.py](Explainability/Attribution.py) computes the three attribution methods and [Summary.py](Explainability/Summary.py) produces global and local results. See [Figures 04–07 and their numerical inputs](../Results/Explainability/README.md).

## ARIMAX order comparison

[Order_Check.py](Order_Check.py) reproduces [Appendix C](../Results/order_comparison.csv) with `python Code\Order_Check.py`. It uses the same training and validation inputs as [Validation.py](Validation.py). The first 201 observations supply the training screen. With d = 1, no drift and a lagged economic PC, try p and q from 0 to 3 under stationarity and invertibility constraints. A common effective sample of 200 observations makes the likelihood penalties comparable. The screen records all attempts, including rejected fits.

The published shortlist in [q_search.json](config/q_search.json) includes the AIC and BIC minima plus low-order alternatives. Chicken adds (1,1,1) to the two distinct minima. Hog futures add (1,1,0) and (1,1,1) to the shared minimum. For these six cases, refit at each of the 29 expanding origins using the forecast specification in [ARIMAX.py](Predict/ARIMAX.py). Check roots and the first fit's standardized innovations after likelihood burn-in, with p + q degrees of freedom deducted in the Ljung–Box tests. Verify the 174 forecasts against the stored price responses.

## Three-stage selection

Use `python Code\Validation.py --target all`. Set `--target chicken` or `--target hog` to restrict the run. Use `--rebuild` to regenerate the intermediate responses from weekly inputs and local weights. Both paths run the same learning code. The test file is not a search input.

The loss J is 0.8 times the mean absolute percentage error across all 29 weeks plus 0.2 times the average of the two largest window errors. Each window error is the mean over nine weeks. The five windows start at offsets 0, 5, 10, 15 and 20. This retains the overall mean and gives additional weight to persistent high errors.

| Decision | Chicken | Hog futures |
| --- | --- | --- |
| Candidate orders (p,d,q) | 012, 111, 212 | 011, 110, 111 |
| Preliminary masks | 137, 193, 201, 255 | 24, 247, 255 |
| Stage 1 queries per start and order | 64 of 128 | 48 of 96 |
| Stage 2 queries per start and order | 384 of 3,060 | 384 of 3,060 |
| Stage 3 queries per start | 128 of 255 | 128 of 255 |

[Search settings](config/q_search.json) define the domains and budgets. Each stage uses seeds 20261101 through 20261120. A state records a partial decision and an action extends it. Each start permutes the decision order, gives priority to untried branches and excludes previously scored leaves. For zero-based episode b and budget B, exploration decreases as ε = 0.55 − 0.45 b/B. Each terminal reward is propagated backward using learning rate 0.5 and discount 1, followed by two replay updates. Follow the largest learned action value at each state to extract a greedy solution for that start. The search budget counts distinct terminal queries per start. Reference evaluations, add-back checks and enumeration are separate.

### 1. Retained change and history

Choose s from 0.25, 0.5, 0.75 and 1, c from 64 and 96 weeks, a preliminary mask and a slope multiplier from 0.25, 0.5, 0.75 and 1. The multiplier scales a historical 52-week slope bounded to [−1, 1]. Reward equals the first query's loss minus the current loss. Half of the possible combinations are queried per start in each market. Discard the provisional mask and multiplier after selecting s and c for each order.

### 2. Residual correction rule

The actions assign eight binary topic indicators and one rule. Start with all topics under every rule. For subsequent masks sample an unvisited rule, then extract the final rule from its learned values. Reward is the benchmark loss minus J before news limiting. After stage 2, the outer loop compares the uncapped hybrid losses of the candidate orders and carries the winning settings into stage 3. The order stays fixed within every Q-learning run. The winning rule determines how to calculate the correction coefficient each week. There is no separate search over a constant β.

The rows of `coefficients` in [Search_Inputs.py](Search_Inputs.py) define the rule IDs. Rules 0–4 use the 52-week slope, 26-week slope, mean of 52/26/13-week slopes, exponential weighting and inverse squared price weighting. Rules 5–10 adjust for sign agreement, shock state, prediction direction, volatility, median absolute error and recent skill. Rule 11 uses a unit coefficient. Rule 7 averages the pooled slope with the same-direction slope if at least eight observations match, otherwise it uses the pooled slope. Every historical estimate ends before the forecast week.

### 3. Final topics and news bound

Compare the no-news forecast with the forecast using all eight topics. For each validation week compute the absolute difference of these forecasts divided by the previous price. The median through that origin times the previous price bounds only the change relative to the no-news forecast. No future target is required. Freeze the final ratio for testing.

Decide whether to include each topic under the retained rule. Each completed decision sequence specifies a nonempty subset. A reduced set must improve both half-period means (14 and 15 weeks) and J relative to all topics and to every single omitted topic added back separately. Score an ineligible set above the all-topic loss by its absolute loss gap plus 1e−8. Reward is the all-topic loss minus this score. Replace an ineligible greedy output with all topics. The last comparison favors more topics on exact loss ties, then the smaller mask ID.

### Audit outputs

Inspect `outputs/validation/`. Files ending in `_stage1.csv` and `_stage2.csv` cover the complete domains at the respective stages. The `_starts.csv` files record the greedy outputs of each seed. The `_orders.csv` files compare learned solutions with enumeration for each order. The `_selection.csv` files list bounded losses and admissibility, including the no-news reference. The `_audit.csv` files compare the learned final masks with the best eligible masks. The `_budget.csv` files reproduce the final-stage best-so-far query comparison in Appendix B. A hit during a search need not equal its final greedy output.

The generated `_final.json` files are checked against the frozen configurations in [config](config/). Forecasts use those frozen configurations. The supplied [validation forecasts](../Results/) are read only after selection to check the reconstructed grid. Generated files never replace the reference data.
