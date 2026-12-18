"""Fit the price model first, then predict its one-step residuals."""
import numpy as np
from . import ARIMA
from Components.Chronos2 import rolling
from settings import RUNTIME


# =============================================
# 1. Price baseline and serial error correction
# =============================================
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
