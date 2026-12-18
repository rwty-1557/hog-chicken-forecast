"""Share a local CPU pipeline for direct prices and residual forecasts."""
import numpy as np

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
    from settings import RAW, RUNTIME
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
            RAW / "chronos2", target, cov, floor, context, first, stop, runtime)))
    return np.asarray(results)
