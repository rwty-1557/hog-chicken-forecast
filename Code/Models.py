"""Dispatch paper IDs to model implementations. All forecasts start from weekly inputs."""
from settings import NAMES, RUNTIME, START, read
import numpy as np

# =============================================
# 1. Frozen parameters and the paper ID catalog
# =============================================
# training.json supplies common defaults. The market files select the
# input group, training settings and combination weights for individual IDs.
TRAINING = read("training.json")
PARAMETERS = {m: read(m + "_comparisons.json") for m in NAMES}
UNIVARIATE = {"Naive": "Naive", "Seasonal Naive": "SeasonalNaive",
              "Random Forest": "RandomForest", "Ridge": "Ridge", "BPNN": "BPNN",
              "SVR": "SVR", "KELM": "KELM", "PSOKELM": "PSOKELM"}


def catalog():
    for market, offset in zip(NAMES, (0, 9)):
        # Positions 5 and 14 in Table 3 use the ARIMA rows from Tables 4 and 5.
        for i, name in zip((1, 2, 3, 4, 6, 7, 8, 9), UNIVARIATE, strict=True):
            yield f"T3-{offset + i:02}", (market, name)
        for key, spec in PARAMETERS[market]["grouped"].items():
            yield key, (market, spec["model"])
        for i, name in enumerate(("Price parallel", "Split parallel", "Wu combination",
                                  "Price hybrid", "Exogenous hybrid", "Proposed"), 1):
            yield f"T6-{i + (6 if offset else 0):02}", (market, name)
        yield ("T6-14" if offset else "T6-13"), (market, "Full parallel")


MODELS = dict(catalog())


# =======================================
# 2. Rolling one-step predictions by seed
# =======================================
# Keep each seed's weekly values separate until Execution computes metrics.
def weekly(seeds, end, cache, predict):
    return {seed: np.array([cache(f"seed_{seed}", str(t), lambda: predict(seed, t))
                            for t in range(START, end)]) for seed in seeds}


# =================================
# 3. Table 3 univariate comparators
# =================================
def univariate(name, data, params, end, cache):
    from importlib import import_module
    algorithm = import_module("Predict." + UNIVARIATE[name])
    y = data["y"]
    if name == "Naive":
        return {0: algorithm.predict(y, START, end)}
    if name == "Seasonal Naive":
        return {0: algorithm.predict(y, START, end, TRAINING["seasonal_period"])}
    # BPNN trains the seed bank together and returns one time series per seed.
    if name == "BPNN":
        values = algorithm.rolling(data, START, end)
        return dict(zip(TRAINING["bpnn"]["seeds"], values, strict=True))

    from Components.Lags import lag_matrix

    # Build a lag matrix once. Each estimator fits only the rows before its origin.
    spec = params[name]
    lag = spec.get("lag", TRAINING["tabular_lag"])
    x = lag_matrix(y, lag)
    seeds = TRAINING["seeds"] if name in ("Random Forest", "PSOKELM") else [0]
    return weekly(seeds, end, cache, lambda seed, t:
                  algorithm.point(x, y, t, lag, spec, seed, TRAINING))


# ===================================
# 4. Tables 4 and 5 grouped forecasts
# ===================================
def grouped(data, spec, end, cache):
    from Components.Features import grouped as prepare
    # Features.grouped selects the available E, A and S channels for this row.
    local = prepare(data, spec)
    family = spec["model"]
    order = TRAINING["common_order"]
    if family == "ARIMA":
        from Predict.ARIMA import point
        values = weekly([0], end, cache, lambda seed, t: point(local, t, order))
    elif family == "ARIMAX":
        from Components.ARIMAX import arimax_point
        # ARIMAX expects one exogenous matrix. Concatenate the active groups in order.
        local["E"] = np.column_stack([local[k] for k in "EAS"])
        values = weekly([0], end, cache, lambda seed, t:
                        arimax_point(local, t, order, 0, True, RUNTIME)["value"])
    elif family == "Chronos-2":
        from Predict.ChronosDirect import predict
        values = {0: predict(local, spec, START, end, cache)}
    else:
        from Components.Training import fitpoint
        from Predict.LSTM import LSTM
        from Predict.BiLSTM import BiLSTM
        from Predict.TCN import TCN
        from Predict.Transformer import Transformer
        from Predict.DLinear import DLinear
        from Predict.PatchTST import PatchTST
        from Predict.iTransformer import iTransformer
        # The architecture class defines the forward pass. Training.fitpoint handles
        # the historical split, early stopping and refit at each forecast origin.
        networks = {cls.__name__: cls for cls in
                    (LSTM, BiLSTM, TCN, Transformer, DLinear, PatchTST, iTransformer)}
        values = weekly(TRAINING["seeds"], end, cache, lambda seed, t:
                        fitpoint(local, networks[family], spec["training"], seed, t)["prediction"])

    # Apply the frozen calibration to the predicted change from last week's price.
    # A scale of 1 preserves the original model forecast.
    previous = data["y"][START-1:end-1]
    return {seed: previous + spec["scale"] * (y - previous) for seed, y in values.items()}


# ============================================
# 5. Table 6 combinations and residual hybrids
# ============================================
def combination(name, data, params, end, cache):
    from Predict import Hybrid, Parallel, WuCombination
    from Components import Residual
    config = params["combination"]
    split = config["parallel"]
    # The parallel variants differ in which channels each price predictor receives.
    if name == "Price parallel":
        settings = dict(order=config["price_order"], window=0, context=split["context"],
                        weight=config["price_parallel_weight"])
        return Parallel.predict(data, settings, "", "EAS", START, end, cache)
    if name == "Split parallel":
        return Parallel.predict(data, split, "E", "AS", START, end, cache)
    if name == "Full parallel":
        full = config["full_parallel"]
        return Parallel.predict(data, {**full, **full["arimax"]}, "EAS", "EAS", START, end, cache)

    # Recompute each selected member under its own cache prefix. The combination
    # uses the seed mean of each member and its validation weight.
    if name == "Wu combination":
        def member(key):
            def scoped(phase, index, compute):
                return cache(key + "/" + phase, index, compute)
            return list(grouped(data, params["grouped"][key], end, scoped).values())
        return WuCombination.predict(config, member)

    # A hybrid predicts the base model's error. The chicken exogenous variant
    # uses the parameters stored under combination.hybrid.
    if name == "Price hybrid":
        return Hybrid.predict(data, config, "", START, end, cache)
    if name == "Exogenous hybrid":
        if "hybrid" in config:
            return Residual.predict(data, config["hybrid"], RUNTIME, START, end, cache,
                                    economic=False, groups="EAS")["forecast"]
        return Hybrid.predict(data, config, "EAS", START, end, cache)
    raise KeyError(name)


# ==================================
# 6. Common comparator return format
# ==================================
# Return a mapping from seed to price path. The second slot is reserved
# for the proposed model's component series.
def comparator(key, data, end, cache):
    market, name = MODELS[key]
    params = PARAMETERS[market]
    if key in params["grouped"]:
        return grouped(data, params["grouped"][key], end, cache), None
    if key.startswith("T3-"):
        return univariate(name, data, params["univariate"], end, cache), None
    return {0: combination(name, data, params, end, cache)}, None
