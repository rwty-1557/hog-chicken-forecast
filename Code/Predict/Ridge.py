from sklearn.linear_model import Ridge
from Components.Lags import standardized


# ============================================
# 1. Ridge regression on historical price lags
# ============================================
def point(x, y, t, lag, params, seed, training):
    train, query = standardized(x, lag, t)
    # Standardizing the predictors makes the L2 penalty comparable across lags.
    # The response remains in the original price unit.
    estimator = Ridge(alpha=params["alpha"])
    return float(estimator.fit(train, y[lag:t]).predict(query)[0])
