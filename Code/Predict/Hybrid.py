"""Fit the price model first, then predict its one-step residuals.

Rows: T6-04, T6-05, T6-10, T6-11.
Run from the project root: python Code/Predict/Hybrid.py --row T6-04 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import RUNTIME, START
import numpy as np
from Predict import ARIMA
from Predict.Chronos2 import rolling

ROWS = ('T6-04', 'T6-05', 'T6-10', 'T6-11')

# =============================================
# 1. Price baseline and serial error correction
# =============================================
from Predict import ARIMAX
def base_changes(data, params, runtime, start, end, checkpoint, economic):
    """Form u[t] from level and difference fits, skipping branches with zero weight."""
    order = params["order"]
    window = params["window"]
    mix = params["level_share"]
    scale = params["change_scale"]
    y = data["y"]

    # The level and difference branches have separate cache keys. Removing
    # the first missing difference shifts its series index back by one.
    def fit(series, offset, label):
        phase = f"ARIMAX/{label}_{int(economic)}"

        def point(t):
            return ARIMAX.arimax_point(series, t - offset, order, window, economic, runtime)

        return np.array([checkpoint(phase, str(t), lambda: point(t))["value"]
                         for t in range(start, end)])

    changes = np.zeros(end - start)
    # Convert a level forecast to a change by subtracting the previous observation.
    if mix != 0:
        changes += mix * (fit(data, 0, "level") - y[start-1:end-1])
    if mix != 1:
        # Apply change_scale only to the branch fitted directly to weekly differences.
        differences = {"y": data["delta"][1:], "E": data["E"][1:]}
        changes += (1 - mix) * scale * fit(differences, 1, "difference")
    return changes


def predict(data, config, groups, start, end, cache):
    floor = RUNTIME["residual_start"]
    order = config["price_order"]
    # Start before the test period so the first forecast has a residual history.
    base = np.array([cache("base", str(t), lambda: ARIMA.point(data, t, order))
                     for t in range(floor, end)])

    # Build realized one-step errors. Chronos uses only prior errors and
    # the covariate groups selected for this hybrid.
    errors = np.full(len(data["y"]), np.nan)
    errors[floor:end] = data["y"][floor:end] - base
    correction = rolling(data, groups, config["residual_context"], start, end,
                         cache, target=errors, floor=floor)
    # Align the base path with the test weeks before adding the correction.
    return base[start-floor:] + correction


# ========================================
# 2. Price-only and exogenous error models
# ========================================
def forecast(key, data, params, end, cache):
    config = params["combination"]
    if key in ("T6-04", "T6-10"):
        return {0: predict(data, config, "", START, end, cache)}
    if "hybrid" not in config:
        return {0: predict(data, config, "EAS", START, end, cache)}

    # The chicken exogenous row fits a level model and scales its correction.
    # Use the same base-change construction as the proposed model, without E.

    spec = config["hybrid"]
    floor = RUNTIME["residual_start"]
    changes = base_changes(data, spec, RUNTIME, floor, end, cache, economic=False)
    residual = np.full(len(data["y"]), np.nan)
    residual[floor:end] = data["delta"][floor:end] - changes
    correction = rolling(data, "EAS", spec["chronos_context"], START, end,
                         cache, target=residual, floor=floor)
    previous = data["y"][START-1:end-1]
    base = spec["base_weight"] * changes[START-floor:]
    inertia = spec["inertia_weight"] * data["delta"][START-1:end-1]
    return {0: previous + base + inertia + spec["chronos_weight"] * correction}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
