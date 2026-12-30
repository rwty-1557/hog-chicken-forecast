"""Validation-selected combination, with each member recomputed from the data.

Rows: T6-03, T6-09.
Run from the project root: python Code/Predict/WuCombination.py --row T6-03 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START
import numpy as np

ROWS = ('T6-03', 'T6-09')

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


# =====================================================
# 2. Recompute every selected member before aggregation
# =====================================================
def forecast(key, data, params, end, cache):
    from Models import comparator

    def member(member_id):
        # Give each constituent its own checkpoint namespace.
        def scoped(phase, index, compute):
            return cache(member_id + "/" + phase, index, compute)

        paths, _ = comparator(member_id, data, end, scoped)
        return list(paths.values())

    return {0: predict(params["combination"], member)}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
