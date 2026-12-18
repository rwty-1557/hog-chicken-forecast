# Table 3, T3-02 and T3-11. Repeat the price from one seasonal cycle ago.
def predict(y, start, end, period):
    # Check that the first origin has a complete cycle of history.
    if not 0 < period <= start:
        raise ValueError("Invalid seasonal period")
    # The paper uses a 52-week period from training.json.
    return y[start-period:end-period].copy()
