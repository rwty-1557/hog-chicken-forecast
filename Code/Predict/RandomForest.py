from sklearn.ensemble import RandomForestRegressor
from Components.Lags import standardized


# =================================
# 1. Random forest on lagged prices
# =================================
# The market settings specify tree depth and minimum leaf size.
# Use one thread per forest because Compare.py can run rows in parallel.
def point(x, y, t, lag, params, seed, training):
    train, query = standardized(x, lag, t)
    estimator = RandomForestRegressor(
        n_estimators=training["rf_trees"], max_depth=params["depth"],
        min_samples_leaf=params["leaf"], random_state=seed, n_jobs=1)
    # The last training label is y[t-1]. Only the lag vector at t is queried.
    return float(estimator.fit(train, y[lag:t]).predict(query)[0])
