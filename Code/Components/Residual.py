"""Combine the statistical change, inertia and the forecast of past residuals."""
import numpy as np
from . import ARIMAX, Chronos2


# =========================================
# 1. Model parameters and forecast interval
# =========================================
def validate(p, r):
    """Validate model parameters and forecast bounds."""
    order, window, context = (p[k] for k in ("order", "window", "chronos_context"))
    if not (len(order)==3 and all(type(x) is int and x>=0 for x in order)
            and type(window) is int and window>=0 and type(context) is int and context>=1):
        raise ValueError("Specify three nonnegative orders, a nonnegative window and a positive Chronos context.")
    for name in ("level_share", "change_scale", "base_weight", "inertia_weight", "chronos_weight"):
        if type(p[name]) not in (int,float) or not np.isfinite(p[name]):
            raise ValueError(f"{name} must be finite.")
    # level_share mixes level and difference fits. The later correction weight
    # can be negative, as in the proposed hog futures model.
    if not 0 <= p["level_share"] <= 1:
        raise ValueError("level_share must be in [0, 1].")
    a,z,floor,n = (r[k] for k in ("test_start", "test_end_exclusive", "residual_start", "total_weeks"))
    if not 2 <= floor < a < z <= n:
        raise ValueError("Invalid forecast interval. Check week indices and dates.")


# ===============================================
# 2. ARIMAX base change on the weekly price scale
# ===============================================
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


# ===============================================
# 3. Historical residuals and Chronos-2 inference
# ===============================================
def predict(data, params, runtime, first, end, checkpoint, *, economic=True, groups=("A", "S")):
    validate(params, runtime)
    floor = runtime["residual_start"]
    y, delta = data["y"], data["delta"]
    if not floor < first < end <= len(y):
        raise ValueError("Invalid forecast interval")
    beta = params["chronos_weight"]
    # A nonzero correction needs base fits before the first requested forecast.
    start = floor if beta else first
    changes = base_changes(data, params, runtime, start, end, checkpoint, economic)
    correction = np.zeros(end - first)
    if beta:
        # The neural branch receives residuals strictly before each forecast week.
        residual = np.full(len(y), np.nan)
        # The residual target uses the raw base change before base_weight and inertia
        # are applied. Each observed error is available from the following week.
        residual[floor:end] = delta[floor:end] - changes
        correction = Chronos2.rolling(data, groups, params["chronos_context"], first, end,
                                      checkpoint, target=residual, floor=floor, runtime=runtime)

    # ==================================================
    # 4. Reconstruct the price and retain its components
    # ==================================================
    previous = y[first-1:end-1]
    # Discard the warm-up part of the base path. Each term now spans [first, end).
    raw = changes[first-start:]
    base = params["base_weight"] * raw
    inertia = params["inertia_weight"] * delta[first-1:end-1]
    # The residual field holds the raw Chronos median. The correction field
    # holds its signed contribution to the final price.
    return {"forecast": previous + base + inertia + beta * correction,
            "previous": previous, "base_change": raw, "base": base, "inertia": inertia,
            "residual": correction, "correction": beta * correction}
