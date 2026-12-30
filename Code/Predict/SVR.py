"""SVR on lagged prices, refitted at each forecast origin.

Rows: T3-07, T3-16.
Run from the project root: python Code/Predict/SVR.py --row T3-07 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read
import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T3-07', 'T3-16')
TRAINING = read("training.json")


# ===============================================
# 2. Lagged price matrix and history-only scaling
# ===============================================
def lag_matrix(y, lag):
    series = pd.Series(y)
    # At origin t the columns run from y[t-1] back to y[t-lag].
    return np.column_stack([series.shift(i).to_numpy() for i in range(1, lag + 1)])


def standardized(x, lag, t):
    fill = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    # The first complete row is lag. The training slice ends before row t.
    train = scale.fit_transform(fill.fit_transform(x[lag:t]))
    query = scale.transform(fill.transform(x[t:t+1]))
    return train, query

# ===============================================
# 3. Fit the estimator and predict a single price
# ===============================================
def point(x, y, t, lag, params, seed, training):
    train, query = standardized(x, lag, t)
    # Estimate the response scale on the same history as the input scaler.
    # This makes epsilon a tolerance in standardized target units.
    labels = y[lag:t]
    mean = float(labels.mean())
    sd = max(float(labels.std()), 1e-8)
    estimator = SVR(C=params["C"], gamma=params["gamma"], epsilon=params["epsilon"])
    estimator.fit(train, (labels - mean) / sd)
    # Convert the prediction back to the original price scale.
    return float(estimator.predict(query)[0] * sd + mean)

# ============================================================
# 4. Repeat the fit with all available prices before each week
# ============================================================
def forecast(key, data, params, end, cache):
    y = data["y"]
    spec = params["univariate"]["SVR"]
    lag = spec.get("lag", TRAINING["tabular_lag"])
    x = lag_matrix(y, lag)
    paths = {}
    for seed in (0,):
        def one_week(t):
            return point(x, y, t, lag, spec, seed, TRAINING)
        values = [cache(f"seed_{seed}", str(t), lambda: one_week(t))
                  for t in range(START, end)]
        paths[seed] = np.asarray(values)
    return paths

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
