"""Blend independent price forecasts with a fixed validation weight.

Rows: T6-01, T6-02, T6-13, T6-07, T6-08, T6-14.
Run from the project root: python Code/Predict/Parallel.py --row T6-01 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import RUNTIME, START
import numpy as np
from Predict.ARIMAX import arimax_point
from Predict.Chronos2 import rolling

ROWS = ('T6-01', 'T6-02', 'T6-13', 'T6-07', 'T6-08', 'T6-14')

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


# =================================================================
# 2. Choose the two input sets and the weight for the requested row
# =================================================================
def forecast(key, data, params, end, cache):
    config = params["combination"]
    split = config["parallel"]
    if key in ("T6-01", "T6-07"):
        spec = dict(order=config["price_order"], window=0, context=split["context"],
                    weight=config["price_parallel_weight"])
        values = predict(data, spec, "", "EAS", START, end, cache)
    elif key in ("T6-02", "T6-08"):
        values = predict(data, split, "E", "AS", START, end, cache)
    else:
        full = config["full_parallel"]
        spec = {**full, **full["arimax"]}
        values = predict(data, spec, "EAS", "EAS", START, end, cache)
    return {0: values}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
