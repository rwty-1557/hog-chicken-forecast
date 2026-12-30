"""Naive price forecast for Table 3.

Rows: T3-01, T3-10.
Run from the project root: python Code/Predict/Naive.py --row T3-01 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START


# ====================================
# 1. Paper row identifiers
# ====================================
ROWS = ('T3-01', 'T3-10')


# ==============================================
# 2. Select an observed price for each test week
# ==============================================
# Table 3, T3-01 and T3-10. Forecast each week with its last observed price.
def predict(y, start, end):
    # The first forecast uses y[start-1]. The predicted change is always zero.
    return y[start-1:end-1].copy()


# ==================================================
# 3. Return the deterministic path with seed ID zero
# ==================================================
def forecast(key, data, params, end, cache):
    return {0: predict(data["y"], START, end)}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
