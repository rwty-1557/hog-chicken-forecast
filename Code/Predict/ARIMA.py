"""ARIMA rolling estimation with convergence checks.

Rows: T4-01, T5-01.
Run from the project root: python Code/Predict/ARIMA.py --row T4-01 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import RUNTIME, START, read
from Features import grouped
import warnings
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T4-01', 'T5-01')
TRAINING = read("training.json")

# =====================================
# 2. Fit acceptance and rolling history
# =====================================
class ConvergenceError(RuntimeError):
    """No configured optimizer yielded an acceptable fit."""


def fit_price(data, t, order, protocol):
    """Apply the specified differencing order and forecast the series on its input scale."""
    # Expanding origin t excludes the price at t.
    left = 0
    y = data["y"][left:t]
    # ============================================
    # 3. Model specification and optimizer retries
    # ============================================
    # Include an intercept for an undifferenced series. Return a forecast on
    # the scale of the supplied response, which can be a level or a change.
    model = SARIMAX(y,order=tuple(order),trend="c" if order[1]==0 else "n",
                    enforce_stationarity=False,enforce_invertibility=False)
    previous = None
    failures = []
    for method, steps, restart in protocol["arimax_fit_attempts"]:
        # Only restart attempts reuse the most recent finite parameter estimate.
        options = {"start_params":previous} if restart and previous is not None else {}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = model.fit(method=method,maxiter=steps,disp=False,**options)
            point = float(np.asarray(fit.forecast(1))[0])
            grad = float(np.max(np.abs(fit.mle_retvals.get("gopt",[np.nan]))))
            if np.isfinite(fit.params).all():
                previous = fit.params
            # Accept a fit only when the optimizer, likelihood, forecast and gradient
            # all pass the configured checks.
            if (fit.mle_retvals.get("converged",False) and np.isfinite(point)
                and np.isfinite(fit.llf) and grad <= protocol["arimax_gradient_limit"]):
                return {"value":point,"train_left":left,"train_right":t-1,
                        "optimizer":method,"gradient":grad}
            failures.append(f"{method}:gradient={grad:.3g}")
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(f"{method}:{exc}")
    raise ConvergenceError(f"ARIMA failed to converge at t={t}, order={order}: "+ ";".join(failures))


def point(data, t, order):
    return fit_price(data, t, order, RUNTIME)["value"]


# =========================================================
# 4. Forecast the selected input group one origin at a time
# =========================================================
def forecast(key, data, params, end, cache):
    spec = params["grouped"][key]
    local = grouped(data, spec)
    order = TRAINING["common_order"]
    paths = {}
    for seed in (0,):
        def one_week(t):
            return point(local, t, order)
        values = [cache(f"seed_{seed}", str(t), lambda: one_week(t))
                  for t in range(START, end)]
        paths[seed] = np.asarray(values)
    # Calibrate the predicted change, keeping the previous observed price fixed.
    previous = data["y"][START - 1:end - 1]
    return {seed: previous + spec["scale"] * (path - previous)
            for seed, path in paths.items()}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
