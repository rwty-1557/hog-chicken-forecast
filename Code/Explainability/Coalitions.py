"""Rebuild all group and channel response surfaces directly from the frozen models."""
from functools import cache
import warnings

from settings import RAW, RUNTIME, START, END, output_root
from checkpoints import Checkpoints, task_lock
from Execution import signature, PROPOSED
from Components import Chronos2 as chronos, Residual
from .Attribution import CONFIG, DONORS, REFS, design, masks

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


# ============================================
# 1. Reference span and checkpoint batch sizes
# ============================================
SPAN = CONFIG["arimax_reference_weeks"]
GROUP_BATCH = CONFIG["group_batch"]
CHANNEL_BATCH = CONFIG["channel_batch"]


def show(message):
    print(message, flush=True)


# =========================================================
# 2. ARIMAX responses on the two original prediction scales
# =========================================================
def trends(data, params, runtime, weeks, expected, market):
    """Freeze per-origin coefficients and re-filter substituted state paths."""
    order = params["order"]
    span = SPAN
    level = params["level_share"] == 1
    assert params["level_share"] in (0, 1)
    assert (params["window"] == 0 if level else params["window"] == span)
    y = data["y"] if level else data["delta"]
    scale = 1 if level else params["change_scale"]
    E = data["E"]
    values = np.empty((len(weeks), len(DONORS), 4))
    for ti, t in enumerate(weeks):
        left = 0 if level else t-span
        real_y = y[left:t]
        imp = SimpleImputer(strategy="median", keep_empty_features=True).fit(E[left:t])
        scl = StandardScaler().fit(imp.transform(E[left:t]))

        def transform(v):
            return scl.transform(imp.transform(v))

        x0 = transform(E[left:t])
        opt_model = SARIMAX(real_y, exog=x0, order=order, trend="c", enforce_stationarity=False,
                            enforce_invertibility=False)
        k, gradmax = None, runtime["arimax_gradient_limit"]
        for method, steps, restart in runtime["arimax_fit_attempts"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = opt_model.fit(method=method, maxiter=steps, disp=False,
                                        **({"start_params":k} if restart and k is not None else {}))
                val = float(np.asarray(fit.forecast(1, exog=transform(E[t:t+1])))[0])
                if np.isfinite(fit.params).all():
                    k = fit.params
                if (fit.mle_retvals.get("converged", False) and np.isfinite(val) and np.isfinite(fit.llf)
                        and np.max(np.abs(fit.mle_retvals.get("gopt", [np.nan]))) <= gradmax):
                    break
            except (ValueError, np.linalg.LinAlgError):
                continue
        else:
            raise RuntimeError(f"Frozen trend refit at origin {t} failed.")
        # Validate against the base change, but return the raw ARIMAX response for attribution.
        offset = real_y[-1] if level else 0
        np.testing.assert_allclose(scale*(val-offset), expected[ti], atol=1e-9, rtol=0)
        for j, r in enumerate(DONORS):
            # For a level forecast, align the last price without changing earlier history.
            ref_y = y[r-span:r].copy()
            if level:
                ref_y += real_y[-1]-ref_y[-1]
                np.testing.assert_allclose(ref_y[-1], real_y[-1], atol=1e-12, rtol=0)
                ref_y = np.r_[real_y[:-span], ref_y]
            ref_x = transform(np.r_[E[left:t-span], E[r-span:r+1]])
            for m, (keep_y, keep_x) in enumerate(masks(2)):
                if m == 3:
                    values[ti, j, m] = val
                    continue
                yy = real_y if keep_y else ref_y
                xx = np.r_[x0, transform(E[t:t+1])] if keep_x else ref_x
                fit0 = opt_model.clone(yy, exog=xx[:-1]).filter(fit.params)
                value = float(np.asarray(fit0.forecast(1, exog=xx[-1:]))[0])
                values[ti, j, m] = value
    show(f"{market}: trend coalition replay complete")
    return values


# ====================================================
# 3. Chronos-2 responses to grouped path substitutions
# ====================================================
def residuals(data, params, runtime, weeks, residual, expected, market, ckpt):
    """Run the frozen Chronos-2 model on entire paired context paths."""
    import torch
    from chronos import Chronos2Pipeline
    period = params["chronos_context"]
    f = runtime["residual_start"]
    assert min(DONORS)-period >= f and max(DONORS) < min(weeks)
    features = np.column_stack([data["A"], data["S"]])
    n_features = features.shape[1]

    @cache
    def path(t):
        hist = residual[t-period:t].astype(np.float32)
        cov = features[t-period:t+1].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            impute = np.nan_to_num(np.nanmedian(cov[:-1], axis=0))
        cov = np.where(np.isfinite(cov), cov, impute).astype(np.float32)
        return hist, cov

    assert all(np.isfinite(path(t)[0]).all() for t in tuple(weeks)+DONORS)
    shape = (len(weeks), len(DONORS), 8)
    output = np.empty(shape)
    # The all-observed path is identical across references. Evaluate it once per week.
    combos = [(i, j, m, tuple(mask)) for i in range(len(weeks)) for j in range(len(DONORS))
              for m, mask in enumerate(masks(3)) if m < 7 or j == 0]
    torch.set_num_threads(runtime["chronos_threads"])
    torch.use_deterministic_algorithms(True)
    if chronos._PIPELINE is None:
        chronos._PIPELINE = Chronos2Pipeline.from_pretrained(str(RAW / "chronos2"),
                                                            device_map="cpu", dtype=torch.float32)
    pipe = chronos._PIPELINE
    keys = [f"cov{j}" for j in range(n_features)]
    for begin in range(0, len(combos), GROUP_BATCH):
        index = combos[begin:begin+GROUP_BATCH]

        def run():
            tasks = []
            for i, j, _, (kh, ka, ks) in index:
                hr, cr = path(int(weeks[i]))
                hb, cb = path(DONORS[j])
                cov = np.column_stack([(cr if ka else cb)[:, :4], (cr if ks else cb)[:, 4:]])
                tasks.append({"target": hr if kh else hb,
                              "past_covariates": {k:cov[:-1, l] for l, k in enumerate(keys)},
                              "future_covariates": {k:cov[-1:, l] for l, k in enumerate(keys)}})
            with torch.inference_mode():
                q, _ = pipe.predict_quantiles(tasks, prediction_length=1, quantile_levels=chronos.QUANTILES,
                        batch_size=runtime["chronos_batch_size"], cross_learning=False)
            return [float(np.asarray(item)[0, 0, chronos.QUANTILES.index(.5)]) for item in q]

        predicted = ckpt("attribution_v1_residual", str(begin), run)
        for (i, j, m, _), v in zip(index, predicted, strict=True):
            output[i, j, m] = v
        if begin % (6 * GROUP_BATCH) == 0:
            show(f"{market}: residual coalition replay {begin+len(index)}/{len(combos)}")
    np.testing.assert_allclose(output[:, 0, -1], expected, atol=1e-6, rtol=0)
    output[:, :, -1] = output[:, 0:1, -1]
    assert np.isfinite(output).all()
    return output


# =====================================================
# 4. Channel effects with all other families held fixed
# =====================================================
def channels(market, data, runtime, params, weeks, residual, d_hat, local, ckpt):
    """Hold residual history and the other family fixed while replacing one channel family."""
    import torch
    from chronos import Chronos2Pipeline
    ctx = params["chronos_context"]
    v = np.column_stack([data["A"], data["S"]])
    hist, cov = {}, {}
    assert min(REFS)-ctx >= runtime["residual_start"] and max(REFS) < weeks[0]
    for t in tuple(weeks)+REFS:
        hist[t] = residual[t-ctx:t].astype(np.float32)
        v0 = v[t-ctx:t+1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = np.nan_to_num(np.nanmedian(v0[:-1], axis=0))
        cov[t] = np.where(np.isfinite(v0), v0, fill).astype(np.float32)
    torch.set_num_threads(runtime["chronos_threads"])
    torch.use_deterministic_algorithms(True)
    if chronos._PIPELINE is None:
        chronos._PIPELINE = Chronos2Pipeline.from_pretrained(str(RAW / "chronos2"),
                                                            device_map="cpu", dtype=torch.float32)
    pipe = chronos._PIPELINE
    keys = [f"cov{k}" for k in range(v.shape[1])]
    spec = [("g2", 0, 4), ("g3", 4, v.shape[1])]
    all_masks = {p: {int(m):x for m, x in enumerate(masks(p))} for p in (4, 8)}
    results = {}
    for family, left, right in spec:
        p = right-left
        universe = all_masks[p]
        at = {tuple(x):m for m, x in universe.items()}
        main = [at[tuple(x)] for x in design(p, False)]
        full = (1 << p)-1
        special = [m for m in universe if m not in main]

        # Add the remaining sentiment masks only at the selected local origin.
        def stream():
            for i, t in enumerate(weeks):
                for j, r in enumerate(REFS):
                    for m in main[:-1]:
                        yield i, t, j, r, m
                    if i == local:
                        for m in special:
                            yield i, t, j, r, m

        tasks = list(stream())
        store = {(i, j, full):d_hat[i] for i in range(len(weeks)) for j in range(len(REFS))}
        for b in range(0, len(tasks), CHANNEL_BATCH):
            items = tasks[b:b+CHANNEL_BATCH]

            def batch():
                feed = []
                for i, t, j, r, m in items:
                    cc = cov[t].copy()
                    cc[:, left:right] = np.where(universe[m], cc[:, left:right], cov[r][:, left:right])
                    feed.append(dict(target=hist[t],
                        past_covariates={k:cc[:-1, l] for l, k in enumerate(keys)},
                        future_covariates={k:cc[-1:, l] for l, k in enumerate(keys)}))
                with torch.inference_mode():
                    q, _ = pipe.predict_quantiles(feed, prediction_length=1, quantile_levels=chronos.QUANTILES,
                                    batch_size=runtime["chronos_batch_size"], cross_learning=False)
                return [float(np.asarray(x)[0, 0, chronos.QUANTILES.index(.5)]) for x in q]

            for (i, t, j, r, m), value in zip(items, ckpt(f"channel_v1_{family}", str(b), batch), strict=True):
                store[i, j, m] = value
            if b % (10 * CHANNEL_BATCH) == 0:
                show(f"{market}: {family} channel replays {b+len(items)}/{len(tasks)}")
        results[family] = store, universe, main
    return results




# ========================================================
# 5. Forecast reconciliation and export of model responses
# ========================================================
def rebuild(market, data, params, reference):
    """Run both branches, then serialize every planned response with its reference date."""
    weeks = np.arange(START, END)
    local = int(np.argmax(abs(data["delta"][weeks])))
    folder = output_root() / "explainability" / "cache" / market
    token = signature()
    with task_lock(folder):
        ckpt = Checkpoints(folder / token, PROPOSED[market] + "_" + token, 25)
        model = Residual.predict(data, params, RUNTIME, START, END, ckpt)
        np.testing.assert_allclose(model["forecast"], reference, rtol=0, atol=1e-4)
        floor = RUNTIME["residual_start"]
        history = np.full(END, np.nan)
        history[floor:] = data["delta"][floor:END] - Residual.base_changes(
            data, params, RUNTIME, floor, END, ckpt, True)
        trend = trends(data, params, RUNTIME, weeks, model["base_change"], market)
        errors = residuals(data, params, RUNTIME, weeks, history, model["residual"], market, ckpt)
        detail = channels(market, data, RUNTIME, params, weeks, history, model["residual"], local, ckpt)

    # Mask bits run left to right in the documented feature order.
    rows = []
    for i, t in enumerate(weeks):
        for branch, values in (("ARIMAX", trend), ("Chronos", errors)):
            for j, ref in enumerate(DONORS):
                for mask, value in enumerate(values[i, j]):
                    rows.append((market, data["week"][t], branch, data["week"][ref], mask, value))
        for family, (store, universe, sample) in detail.items():
            for j, ref in enumerate(REFS):
                for mask in (universe if i == local else sample):
                    rows.append((market, data["week"][t], family, data["week"][ref], mask, store[i, j, mask]))
    return pd.DataFrame(rows, columns=["market", "date", "branch", "reference_date", "mask", "response"])
