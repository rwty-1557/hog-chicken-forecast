"""Dispatch paper IDs to model implementations. All forecasts start from weekly inputs."""
from settings import NAMES, read
from importlib import import_module

# =============================================
# 1. Frozen parameters and the paper ID catalog
# =============================================
# training.json supplies common defaults. The market files select the
# input group, training settings and combination weights for individual IDs.
PARAMETERS = {m: read(m + "_comparisons.json") for m in NAMES}
UNIVARIATE = {"Naive": "Naive", "Seasonal Naive": "SeasonalNaive",
              "Random Forest": "RandomForest", "Ridge": "Ridge", "BPNN": "BPNN",
              "SVR": "SVR", "KELM": "KELM", "PSOKELM": "PSOKELM"}


def catalog():
    # Publication IDs are stable even if the display order changes.
    for market in NAMES:
        offset = {"chicken": 9, "hog": 0}[market]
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


# =========================================================
# 2. Route each ID to the file that performs the actual fit
# =========================================================
MODULES = {
    **UNIVARIATE,
    "Chronos-2": "Chronos2",
    "Price parallel": "Parallel", "Split parallel": "Parallel", "Full parallel": "Parallel",
    "Wu combination": "WuCombination",
    "Price hybrid": "Hybrid", "Exogenous hybrid": "Hybrid",
}


def comparator(key, data, end, cache):
    market, name = MODELS[key]
    module = import_module("Predict." + MODULES.get(name, name))
    if key not in module.ROWS:
        raise ValueError(f"{key} is not supported by {module.__name__}")
    # Apply the validation settings before each fit, including standalone commands.
    cfg = PARAMETERS[market]["frozen"][key]
    if name == "BPNN":
        module.PARAMS.update(cfg["arguments"])
    elif name in ("ARIMA", "ARIMAX"):
        module.TRAINING = dict(module.TRAINING, common_order=cfg["arguments"]["order"])
    values = module.forecast(key, data, PARAMETERS[market], end, cache)
    previous = data["y"][229:end-1]
    return {s: previous + cfg["scale"] * (v - previous) for s, v in values.items()}, None
