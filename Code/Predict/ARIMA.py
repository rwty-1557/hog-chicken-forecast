"""Price-only ARIMA with the same fitting criteria as the exogenous branch."""
from Components.ARIMAX import arimax_point
from settings import RUNTIME


# ==========================================
# 1. Price-only ARIMA at one forecast origin
# ==========================================
def point(data, t, order):
    # A zero window uses all prior prices. False disables exogenous regressors.
    # The caller supplies the order for the grouped baseline or the hybrid.
    return arimax_point(data, t, order, 0, False, RUNTIME)["value"]
