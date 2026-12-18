from sklearn.svm import SVR
from Components.Lags import standardized


# =======================================
# 1. Support vector regression for week t
# =======================================
def point(x, y, t, lag, params, seed, training):
    train, query = standardized(x, lag, t)
    # Estimate the response scale on the same history as the input scaler.
    # This makes epsilon a tolerance in standardized target units.
    labels = y[lag:t]
    mean = float(labels.mean())
    sd = max(float(labels.std()), 1e-8)
    estimator = SVR(C=params["C"], gamma=params["gamma"], epsilon=params["epsilon"])
    estimator.fit(train, (labels - mean) / sd)
    # Convert the prediction back to the original price scale.
    return float(estimator.predict(query)[0] * sd + mean)
