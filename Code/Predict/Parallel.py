"""Blend independent price forecasts with a fixed validation weight."""
import numpy as np
from Components.ARIMAX import arimax_point
from Components.Chronos2 import rolling
from settings import RUNTIME


# =====================================================
# 1. Independent statistical and neural price forecasts
# =====================================================
def predict(data, params, base_groups, deep_groups, start, end, cache):
    base = data.copy()
    # An empty base group selects price-only ARIMA. Otherwise the statistical
    # branch receives the specified columns in their configured order.
    if base_groups:
        base["E"] = np.column_stack([data[key] for key in base_groups])

    def point(t):
        return arimax_point(base, t, params["order"], params["window"],
                            bool(base_groups), RUNTIME)["value"]

    # Both branches predict a price for the same week. The stored weight is
    # the statistical branch's share, with the remainder assigned to Chronos.
    arima = np.array([cache("base", str(t), lambda: point(t)) for t in range(start, end)])
    chronos = rolling(data, deep_groups, params["context"], start, end, cache)
    weight = params["weight"]
    return weight * arima + (1 - weight) * chronos
