"""SeasonalNaive price forecast for Table 3.

Rows: T3-02, T3-11.
Run from the project root: python Code/Predict/SeasonalNaive.py --row T3-02 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read


# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T3-02', 'T3-11')
TRAINING = read("training.json")


# ==============================================
# 2. Select an observed price for each test week
# ==============================================
# Table 3, T3-02 and T3-11. Repeat the price from one seasonal cycle ago.
def predict(y, start, end, period):
    # Check that the first origin has a complete cycle of history.
    if not 0 < period <= start:
        raise ValueError("Invalid seasonal period")
    # The paper uses a 52-week period from training.json.
    return y[start-period:end-period].copy()


# ==================================================
# 3. Return the deterministic path with seed ID zero
# ==================================================
def forecast(key, data, params, end, cache):
    return {0: predict(data["y"], START, end, TRAINING["seasonal_period"])}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
