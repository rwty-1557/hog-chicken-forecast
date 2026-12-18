"""Kernel extreme learning machine with history-only min-max scaling."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


# =================================================
# 1. Pairwise distances for the radial basis kernel
# =================================================
def squared_distance(a, b):
    """Compute pairwise squared Euclidean distances."""
    return np.sum(a * a, axis=1)[:, None] + np.sum(b * b, axis=1)[None, :] - 2 * a @ b.T


# ==============================================
# 2. Training-window scaling and kernel solution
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
# 3. Single-week forecast with the selected kernel parameters
# ===========================================================
def point(x, y, t, lag, params, seed, training):
    # Both the fixed KELM and PSOKELM call this fit after choosing C and theta.
    window = KernelWindow(x[lag:t], y[lag:t])
    distance = window.test_distance(x[t:t+1])
    return float(window.output(distance, params["C"], params["theta"])[0][0])
