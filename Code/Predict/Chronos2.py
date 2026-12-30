"""Chronos-2 Small inference for direct predictions and residual correction.

Rows: T4-09, T4-18, T4-27, T4-36, T5-09, T5-18, T5-27, T5-36.
Run from the project root: python Code/Predict/Chronos2.py --row T4-09 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START
from Features import grouped
import numpy as np
import pandas as pd

ROWS = ('T4-09', 'T4-18', 'T4-27', 'T4-36', 'T5-09', 'T5-18', 'T5-27', 'T5-36')
# =============================================
# 1. Local CPU pipeline and requested quantiles
# =============================================
QUANTILES = [.01, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .99]
_PIPELINE = None


# ================================================
# 2. Construct independent one-step forecast tasks
# ================================================
def predict_block(weight_dir, target, cov, left_floor, context, start, end, runtime, names=None):
    """Forecast the one-step median using past targets and time-aligned covariates."""
    import torch
    from chronos import Chronos2Pipeline

    global _PIPELINE
    torch.set_num_threads(runtime["chronos_threads"])
    torch.use_deterministic_algorithms(True)
    # Load the frozen model once per worker and reuse it across inference batches.
    if _PIPELINE is None:
        _PIPELINE = Chronos2Pipeline.from_pretrained(str(weight_dir), device_map="cpu", dtype=torch.float32)
    names = names if names is not None else [f"cov{j}" for j in range(cov.shape[1])]
    tasks = []
    for t in range(start, end):
        # Respect both the available history and the configured context length.
        left = max(left_floor, t - context)
        past = cov[left:t]
        # Estimate imputation values from this origin's history only. An entirely
        # missing historical column falls back to zero.
        median = np.nan_to_num(np.nanmedian(past, axis=0))
        past = np.where(np.isfinite(past), past, median).astype(np.float32)
        current = np.where(np.isfinite(cov[t]), cov[t], median).astype(np.float32)
        history = target[left:t].astype(np.float32)
        if not len(history) or not np.isfinite(history).all():
            raise ValueError(f"Chronos requires finite nonempty target history at t={t}.")
        # The future covariate slot contains inputs already aligned by data_load.py.
        # The target slice stops at t-1 even when several origins share a batch.
        tasks.append({
            "target": history,
            "past_covariates": {n: past[:, j] for j, n in enumerate(names)},
            "future_covariates": {n: current[j:j+1] for j, n in enumerate(names)},
        })

    # ================================================
    # 3. Extract the median prediction for each origin
    # ================================================
    with torch.inference_mode():
        quantiles, _ = _PIPELINE.predict_quantiles(
            tasks, prediction_length=1, quantile_levels=QUANTILES,
            batch_size=runtime["chronos_batch_size"], cross_learning=False,
        )
    # Select the first target, the one-week horizon and the 0.5 quantile.
    values = [float(np.asarray(item)[0, 0, QUANTILES.index(.5)]) for item in quantiles]
    if len(values) != end - start or not np.isfinite(values).all():
        raise ValueError("Unexpected number of Chronos forecasts or non-finite values.")
    return values


# ================================================
# 4. Assemble rolling forecasts from cached blocks
# ================================================
def rolling(data, groups, context, start, end, cache, *, target=None, floor=0, runtime=None):
    from settings import DATA, RUNTIME
    if runtime is None:
        runtime = RUNTIME
    # Callers may supply price changes or base-model errors instead of price levels.
    if target is None:
        target = data["y"]
    cov = np.column_stack([data[key] for key in groups]) if groups else np.empty((len(target), 0))
    step = runtime["chronos_block_weeks"]
    results = []
    # A block groups separate one-step tasks. The last block may contain fewer weeks.
    for first in range(start, end, step):
        stop = min(first + step, end)
        results.extend(cache("Chronos", f"{first}_{stop}", lambda: predict_block(
            DATA / "chronos2", target, cov, floor, context, first, stop, runtime)))
    return np.asarray(results)


# ============================================
# 5. Direct levels or clipped price increments
# ============================================
def predict(data, spec, start, end, cache):
    delta = spec["target"] == "delta"
    # A change target starts at index 1 because the first price has no predecessor.
    forecasts = rolling(data, "EAS"[:spec["group"]], spec["context"], start, end, cache,
                        target=data["delta"] if delta else data["y"], floor=int(delta))

    # For changes, cap the forecast at the median absolute change observed
    # over the preceding cap_weeks, then add it to last week's price.
    if delta:
        history = pd.Series(np.abs(data["delta"])).shift(1)
        limit = history.rolling(spec["cap_weeks"]).median().to_numpy()[start:end]
        forecasts = data["y"][start-1:end-1] + np.clip(forecasts, -limit, limit)
    return forecasts

# ========================================================
# 6. Select the feature groups and restore the price scale
# ========================================================
def forecast(key, data, params, end, cache):
    spec = params["grouped"][key]
    local = grouped(data, spec)
    paths = {0: predict(local, spec, START, end, cache)}
    # Calibrate the predicted change, keeping the previous observed price fixed.
    previous = data["y"][START - 1:end - 1]
    return {seed: previous + spec["scale"] * (path - previous)
            for seed, path in paths.items()}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
