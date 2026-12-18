"""Direct level prediction or clipped one-week price increments."""
import numpy as np
import pandas as pd
from Components.Chronos2 import rolling


# =========================================================
# 1. Direct Chronos-2 forecasts for the grouped comparisons
# =========================================================
def predict(data, spec, start, end, cache):
    delta = spec["target"] == "delta"
    # A change target starts at index 1 because the first price has no predecessor.
    forecasts = rolling(data, "EAS"[:spec["group"]], spec["context"], start, end, cache,
                        target=data["delta"] if delta else data["y"], floor=int(delta))

    # For changes, cap the forecast at the median absolute change observed
    # over the preceding cap_weeks, then add it to last week's price.
    if delta:
        history = pd.Series(np.abs(data["delta"])).shift(1)
        limit = history.rolling(spec["cap_weeks"]).median().to_numpy()[start:end]
        forecasts = data["y"][start-1:end-1] + np.clip(forecasts, -limit, limit)
    return forecasts
