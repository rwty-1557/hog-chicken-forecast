import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ===================================
# 1. Price history for tabular models
# ===================================
def lag_matrix(y, lag):
    series = pd.Series(y)
    # At origin t the columns run from y[t-1] back to y[t-lag].
    return np.column_stack([series.shift(i).to_numpy() for i in range(1, lag + 1)])


# ==============================================
# 2. Historical scaling and the single query row
# ==============================================
def standardized(x, lag, t):
    fill = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    # The first complete row is lag. The training slice ends before row t.
    train = scale.fit_transform(fill.fit_transform(x[lag:t]))
    query = scale.transform(fill.transform(x[t:t+1]))
    return train, query
