"""KELM on lagged prices, refitted at each forecast origin.

Rows: T3-08, T3-17.
Run from the project root: python Code/Predict/KELM.py --row T3-08 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve


# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T3-08', 'T3-17')
TRAINING = read("training.json")


# ==========================================
# 2. Build lag windows before kernel fitting
# ==========================================
def lag_matrix(y, lag):
    series = pd.Series(y)
    # At origin t the columns run from y[t-1] back to y[t-lag].
    return np.column_stack([series.shift(i).to_numpy() for i in range(1, lag + 1)])

# =================================================
# 3. Pairwise distances for the radial basis kernel
# =================================================
def squared_distance(a, b):
    """Compute pairwise squared Euclidean distances."""
    return np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2 * a @ b.T


# ==============================================
# 4. Training-window scaling and kernel solution
# ==============================================
class KernelWindow:
    """Scale each historical window to [-1, 1] and cache RBF distances. Theta divides squared distance."""

    def __init__(self, X_train, y_train):
        X, y = (np.asarray(X_train, float), np.asarray(y_train, float))
        if X.ndim != 2 or y.shape != (len(X),) or (not np.isfinite(X).all()) or (not np.isfinite(y).all()):
            raise ValueError('Invalid shapes or missing values in the training data.')
        self.x_min, self.x_max = (X.min(axis=0), X.max(axis=0))
        span = self.x_max - self.x_min
        if np.any(span <= 0) or np.ptp(y) <= 0:
            raise ValueError('Cannot apply min-max scaling to a constant training column.')
        self.x_gain = 2 / span
        self.train_x = (X - self.x_min) * self.x_gain - 1
        self.y_min, self.y_span = (float(y.min()), float(np.ptp(y)))
        self.train_y = (y - self.y_min) * 2 / self.y_span - 1
        # Cache the distance matrix so the same fold can evaluate many C and theta pairs.
        self.train_distance = squared_distance(self.train_x, self.train_x)
        self.fit_n = len(y)

    # Apply the training bounds to the query before measuring its distances.
    def test_distance(self, X):
        a = (np.atleast_2d(np.asarray(X, float)) - self.x_min) * self.x_gain - 1
        return squared_distance(a, self.train_x)

    def solve(self, C, theta):
        """Solve for the weights of K + I/C by Cholesky factorization."""
        # A larger theta slows the decay with distance. The diagonal term 1/C
        # regularizes the solve without forming an explicit matrix inverse.
        gram = np.exp(-self.train_distance / theta)
        gram.flat[::len(gram) + 1] += 1 / C
        return cho_solve(cho_factor(gram, lower=True, check_finite=False), self.train_y, check_finite=False)

    def output(self, distance, C, theta):
        weight = self.solve(C, theta)
        normalized = np.exp(-distance / theta) @ weight
        # Convert the normalized response from [-1, 1] to the training price scale.
        original = (normalized + 1) * self.y_span / 2 + self.y_min
        return (original, normalized, weight)


# ===========================================================
# 5. Single-week forecast with the selected kernel parameters
# ===========================================================
def point(x, y, t, lag, params, seed, training):
    # Both the fixed KELM and PSOKELM call this fit after choosing C and theta.
    window = KernelWindow(x[lag:t], y[lag:t])
    distance = window.test_distance(x[t:t+1])
    return float(window.output(distance, params["C"], params["theta"])[0][0])


# ============================================================
# 6. Repeat the fit with all available prices before each week
# ============================================================
def forecast(key, data, params, end, cache):
    y = data["y"]
    spec = params["univariate"]["KELM"]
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
