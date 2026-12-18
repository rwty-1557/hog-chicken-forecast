"""Validation-selected combination, with each member recomputed from the data."""
import numpy as np


# ===============================================
# 1. Three-member combination for T6-03 and T6-09
# ===============================================
def predict(config, run_member):
    # Wu_Weights.py reproduces the validation selection. Keep members and
    # weights in the same order when calling the forecasting models.
    keys, weights = config["members"], config["weights"]
    if len(set(keys)) != 3 or min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError("Expected three distinct members and convex weights")
    # Average the seeds within each member before weighting its weekly series.
    return sum(weight * np.mean(run_member(key), axis=0)
               for key, weight in zip(keys, weights, strict=True))
