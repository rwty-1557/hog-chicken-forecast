# Table 3, T3-01 and T3-10. Forecast each week with its last observed price.
def predict(y, start, end):
    # The first forecast uses y[start-1]. The predicted change is always zero.
    return y[start-1:end-1].copy()
