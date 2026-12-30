"""PSOKELM on lagged prices, refitted at each forecast origin.

Rows: T3-09, T3-18.
Run from the project root: python Code/Predict/PSOKELM.py --row T3-09 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
import hashlib


# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T3-09', 'T3-18')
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


# ==============================
# 5. Reproducible particle draws
# ==============================
class RandomStream:
    """Count draws from a reproducible MT19937 random stream."""

    def __init__(self, seed):
        self.generator = np.random.RandomState(seed)
        self.draws = 0

    def random(self, size):
        self.draws += int(np.prod(size)) if isinstance(size, tuple) else int(size)
        return self.generator.random_sample(size)

    def skip(self, count):
        self.random(int(count))

    def fingerprint(self):
        state = self.generator.get_state()
        return hashlib.sha256(state[1].tobytes() + str(state[2:]).encode()).hexdigest()


# ========================================
# 6. Particle swarm search for C and theta
# ========================================
def optimize(objective, stream, cfg):
    """Minimize historical loss using bounded particle swarm optimization with a constriction factor."""
    lower, upper = (np.asarray(cfg['lower']), np.asarray(cfg['upper']))
    n, loops = (int(cfg['population']), int(cfg['iterations']))
    # The constriction factor controls the velocity update. The two search
    # dimensions have separate limits derived from their allowed ranges.
    phi = cfg['phi1'] + cfg['phi2']
    chi = 2 / abs(2 - phi - np.sqrt(phi * phi - 4 * phi))
    limit = cfg['velocity_fraction'] * (upper - lower)
    position = np.empty((n, 2))
    velocity = np.zeros_like(position)
    personal = np.empty_like(position)
    personal_cost = np.full(n, np.inf)
    best, best_cost = (None, np.inf)
    trials, curve = ([], [])
    draw_start, random_start = (stream.draws, stream.fingerprint())

    def evaluate(p, iteration, particle):
        value = float(objective(p.copy()))
        if not np.isfinite(value):
            raise FloatingPointError('Non-finite particle swarm objective.')
        trials.append(dict(evaluation=len(trials) + 1, iteration=iteration, particle=particle, C=float(p[0]), theta=float(p[1]), objective=value))
        return value

    # Initialize personal bests and the global best from the first evaluations.
    for j in range(n):
        position[j] = lower + stream.random(2) * (upper - lower)
        personal_cost[j] = evaluate(position[j], 0, j)
        personal[j] = position[j]
        if personal_cost[j] < best_cost:
            best, best_cost = (position[j].copy(), personal_cost[j])

    # Move each particle toward its own best point and the current global best.
    for iteration in range(1, loops + 1):
        for j in range(n):
            velocity[j] = chi * velocity[j] + chi * cfg['phi1'] * stream.random(2) * (personal[j] - position[j]) + chi * cfg['phi2'] * stream.random(2) * (best - position[j])
            # Bound velocity before applying the parameter limits to the new position.
            velocity[j] = np.clip(velocity[j], -limit, limit)
            position[j] = np.clip(position[j] + velocity[j], lower, upper)
            value = evaluate(position[j], iteration, j)
            if value < personal_cost[j]:
                personal[j], personal_cost[j] = (position[j].copy(), value)
                if value < best_cost:
                    best, best_cost = (position[j].copy(), value)
        curve.append(float(best_cost))
    return dict(C=float(best[0]), theta=float(best[1]), objective=float(best_cost), convergence=curve, evaluations=len(trials), trials=trials, rng_draw_start=draw_start, rng_draw_end=stream.draws, rng_start_sha256=random_start)


# =========================================================
# 7. Expanding-window validation inside one forecast origin
# =========================================================
def historical_folds(X, y, origin, points=29, start=3):
    """Construct expanding-window one-step folds from data ending at origin - 1."""
    if len(X) != origin or len(y) != origin:
        raise ValueError('Inner folds require history truncated at the forecast origin.')
    result = []
    # Each fold predicts i from earlier rows only. The query distances can be
    # reused for every particle evaluated at this origin.
    for i in range(origin - points, origin):
        window = KernelWindow(X[start:i], y[start:i])
        result.append((window, window.test_distance(X[i:i + 1]), float(y[i]), i))
    return result


# Compare candidates by RMSE over the inner forecasts on the price scale.
def historical_objective(params, folds):
    errors = []
    for window, distance, truth, _ in folds:
        prediction, _, _ = window.output(distance, *params)
        errors.append((float(prediction[0]) - truth) ** 2)
    return float(np.sqrt(np.mean(errors)))


# ================================================
# 8. Select parameters and refit for the next week
# ================================================
def point(x, y, t, lag, params, seed, training):
    folds = historical_folds(x[:t], y[:t], t, training["pso_inner_points"], lag)
    # Derive the stream from both seed and origin so resuming a later week
    # does not require replaying the draws from earlier weeks.
    stream = RandomStream(seed + training["seed_origin_stride"] * t)
    best = optimize(lambda v: historical_objective(v, folds), stream, training["pso"])
    window = KernelWindow(x[lag:t], y[lag:t])
    distance = window.test_distance(x[t:t+1])
    return float(window.output(distance, best["C"], best["theta"])[0][0])


# ============================================================
# 9. Repeat the fit with all available prices before each week
# ============================================================
def forecast(key, data, params, end, cache):
    y = data["y"]
    spec = params["univariate"]["PSOKELM"]
    lag = spec.get("lag", TRAINING["tabular_lag"])
    x = lag_matrix(y, lag)
    paths = {}
    for seed in TRAINING["seeds"]:
        def one_week(t):
            return point(x, y, t, lag, spec, seed, TRAINING)
        values = [cache(f"seed_{seed}", str(t), lambda: one_week(t))
                  for t in range(START, end)]
        paths[seed] = np.asarray(values)
    return paths

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
