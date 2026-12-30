# Weekly chicken prices and hog futures prices

[中文使用说明](README_CN.md) · **[Download the complete v2.0.0 reproduction package](https://github.com/rwty-1557/hog-chicken-forecast/releases/download/v2.0.0/chicken-hog-forecast-v2.0.0.zip)** · [Release notes](https://github.com/rwty-1557/hog-chicken-forecast/releases/tag/v2.0.0)

The complete ZIP contains the source code, original news articles, weekly data, reference results and Chronos-2 Small weights. Extract it before running `setup_env.cmd`. A Git checkout or GitHub's automatic source archive omits the weights. To run that copy, restore `Data/chronos2/model.safetensors` from the matching release at the same relative path.

[Data dictionary](Data/README.md) · [Rebuild sentiment indices](Code/News/README.md) · [Result columns](Results/README.md)

Open [model IDs](Code/README.md), [metrics](Results/metrics.csv), [weekly forecasts](Results/weekly.csv) or [interpretability](Results/Explainability/README.md) without installing software.

| Market | ID | ARIMAX | Retained change s | Context | Sentiment mask | Correction | Test MAPE |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| Chicken | T6-12 | (1,1,1) | 1 | 64 | 249 | Unit | 2.213515% |
| Hog futures | T6-06 | (1,1,1) | 0.25 | 96 | 255 | Directional slope | 2.006367% |

## Forecast construction

The 288 Mondays are split into 201 training weeks, 29 validation weeks and 58 test weeks. Both models apply one internal difference. Both markets select (1,1,1) by comparing the validation losses of the hybrid forecasts for each candidate order.

1. Fit an expanding ARIMAX with lagged economic inputs. Retain s times the predicted change from the previous price. Observe the one-step error after the actual price arrives.
2. Forecast that error with Chronos-2 Small at q = 0.5, using attention PCs alone and again with selected news. Chicken uses unit correction. Hog futures average a 52-week slope with a same-sign slope when at least eight same-sign cases exist. Bound each slope to [−1, 1].
3. To select the final topics, hold the learned benchmark and correction settings fixed. Compare nonempty topic subsets by Q-learning. The loss weights mean validation MAPE by 0.8 and the two worst of five nine-week windows by 0.2. Deletions must improve both chronological halves and combined loss relative to all topics and each one-topic add-back. Twenty starts each query 128 different masks. Minimize loss over admissible greedy solutions with fallback to the full set.
4. Compute the median absolute difference between eight-topic and no-news forecasts relative to the previous price. Validation uses a running median up to each origin. Freeze the final ratio for testing. Add the no-news correction and only the incremental news effect bounded by ±ratio × previous price.

## How parameters are selected

Run `python Code\Validation.py` for the two markets. Only the first 230 weeks enter selection. Each stage uses 20 independent starts and retains the greedy output with the lowest validation loss. The starts share the same dates.

1. For each order, learn the retained change s and context c along with a provisional topic set and a slope multiplier. Only s and c carry forward.
2. With s and c fixed, learn a nonempty topic set and a correction rule. Compare these Q-learning solutions across orders using the same loss. Retain the selected order and rule and discard the provisional topic set.
3. Apply the running news bound and repeat topic selection under the retained rule. The full set is the fallback. Freeze the final mask and median ratio before forecasting the test weeks.

Complete enumeration at each stage measures loss gaps under the same constraints. It does not replace a learned decision. See [candidate sets, rewards and checks](Code/README.md#three-stage-selection).

## Quick start

1. Install [64-bit Python 3.13](https://www.python.org/downloads/release/python-3133/) and select Add Python to PATH. The reference system runs Windows x64 and Python 3.13.3. Use a short local path outside sync folders and reserve at least 3 GB. macOS and Linux are untested.
2. Double-click `setup_env.cmd`. Initial installation requires internet access unless wheels are available locally. Setup creates `.venv`, installs CPU PyTorch and pinned dependencies, checks the environment, matches weekly sources to both markets’ final inputs and recomputes metrics and DM tests from the supplied forecasts. It then runs two forecast weeks for each proposed model and checks all four predictions. Wait for `Ready`. Inference uses local weights.
3. Open CMD at the package root. Run the first line once in each new window to activate the environment. Then choose one Python command. Start with the model list or a two-week smoke test.

```bat
.venv\Scripts\activate
python Code\Final_Predict.py --target all --smoke
python Code\Final_Predict.py --target all
python Code\Compare.py --list
python Code\Compare.py --row T5-07 T4-25
python Code\Compare.py --table 3 --target chicken
python Code\Evaluate.py --computed
```

## Reproduce the evidence

Run from the activated environment. Full training of neural comparators and reconstruction can take considerable time.

| Command | Purpose |
| --- | --- |
| `python Code\Evaluate.py --xlsx` | Check supplied forecasts, 102 rows and 100 pairs. Export Tables 3–6 without fitting. |
| `python Code\Validation.py` | Run three-stage Q-learning and full enumeration from stored responses. Add `--rebuild` for fresh ARIMAX and Chronos-2 inference across all six market–order pairs. |
| `python Code\Wu_Weights.py` | Replay the separate three-member combination. |
| `python Code\Compare.py --target all --jobs 2` | Fit 102 IDs. Table 3 has nine entries per market including the reused ARIMA rows. Table 4 uses chicken T5 IDs. Table 5 uses hog T4 IDs. Table 6 includes both markets. |
| `python Code\Evaluate.py --computed` | Compare completed 58-week runs under outputs/forecasts with the supplied records. |
| `python Code\Explain.py --target all` | Compute SHAP, LIME and Shapley regression from stored responses. Add `--rebuild` to rerun perturbations. |
| `python Code\News\prepare_news.py --run` | Rebuild both weekly topic series from original articles. |
| `python datacreate.py` | Check weekly files against the six time splits. |

See [data definitions](Data/README.md), [model implementations](Code/README.md) and [output conventions](Results/README.md). Generated files stay under outputs/. See [terms](LICENSE) and the [weight license](Data/chronos2/LICENSE).

## Offline installation

On a connected computer with the same platform and Python version, run the following commands from the package directory. Copy the entire wheel directory to the target machine and use `setup_env.cmd --wheelhouse D:\wheels`. The single `requirements.txt` pins all packages. Download the CPU wheel from the PyTorch index first.

```bat
py -3.13 -m pip download --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.9.0+cpu -d D:\wheels
py -3.13 -m pip download --only-binary=:all: -r requirements.txt --find-links D:\wheels -d D:\wheels
```

See [LICENSE](LICENSE) for code, data and third-party terms.
