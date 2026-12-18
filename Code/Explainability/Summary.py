"""Reproduce the group and channel statistics behind the four explanation figures."""
from settings import START, END
from data_load import PRICE_COLUMNS
from .Attribution import CONFIG, DONORS, REFS, masks, design, explain
import numpy as np
import pandas as pd

# ======================================================
# 1. Reported quantities and circular bootstrap settings
# ======================================================
METHODS = ("SHAP", "LIME", "Shapley regression")
RESAMPLES = CONFIG["bootstrap_draws"]
BLOCK = CONFIG["block_weeks"]
BOOTSTRAP_SEED = CONFIG["bootstrap_seed"]


def features(market):
    """Order the bits from left to right using the model columns for each market."""
    return {"ARIMAX": ["g0", "g1"], "Chronos": ["g0", "g2", "g3"],
            "g2": PRICE_COLUMNS[market][2], "g3": PRICE_COLUMNS[market][3]}


def field(name):
    """Expose paper sentiment identifiers without changing the model's column order."""
    return name.replace("_fmsi_", "_fsi_").upper() if "_fmsi_" in name else name


# ========================================
# 2. Reference averaging and mask coverage
# ========================================
def neighborhood(frame, columns, dates, references, local):
    """Require each planned mask exactly once per origin and reference week."""
    p = len(columns)
    full = masks(p)
    sample = design(p, False) if p == 8 else full
    ids = sample @ (1 << np.arange(p - 1, -1, -1))
    panel = frame.pivot(index=["date", "reference_date"], columns="mask", values="response")
    order = pd.MultiIndex.from_product([dates, references])
    if (not panel.index.sort_values().equals(order) or set(panel.columns) != set(range(2**p))
            or frame.response.isna().any() or not np.isfinite(frame.response).all()):
        raise ValueError("Unexpected dates, references, masks or non-finite coalition responses.")
    values = panel.loc[order, list(range(2**p))].to_numpy().reshape(len(dates), len(references), -1)
    required = np.zeros_like(values, dtype=bool)
    required[:, :, ids] = True
    required[local, :, :] = True
    np.testing.assert_array_equal(np.isfinite(values), required)
    # Keeping every feature makes the reference choice immaterial.
    np.testing.assert_allclose(np.ptp(values[:, :, -1], axis=1), 0, atol=1e-10, rtol=0)
    mean = values.mean(axis=1)
    return sample, mean[:, ids], full, mean[local]


# ==============================================
# 3. Global shares and exact local contributions
# ==============================================
def share(values):
    """Normalize within each method and panel, including bootstrap replicates."""
    total = values.sum(axis=-1, keepdims=True)
    return np.divide(100 * values, total, out=np.zeros_like(values), where=total > 0)


def summarize(market, params, data, reference, frame):
    """Return all weekly fits, global shares and the exact local panels."""
    dates = data["week"][START:END]
    delta = data["delta"][START:END]
    local = int(np.argmax(np.abs(delta)))
    labels = features(market)
    if set(frame.market) != {market} or set(frame.branch) != set(labels):
        raise ValueError("Incomplete branch set or wrong market.")
    # The same circular four-week blocks are used across all methods and inputs.
    n = len(dates)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    starts = rng.integers(0, n, (RESAMPLES, (n + BLOCK - 1) // BLOCK, 1))
    draws = ((starts + np.arange(BLOCK)) % n).reshape(RESAMPLES, -1)[:, :n]
    weekly, overall, detail = [], [], []
    full = {}
    for branch, columns in labels.items():
        is_group = branch in ("ARIMAX", "Chronos")
        refs = data["week"][list(DONORS if is_group else REFS)]
        X, responses, X_all, chosen = neighborhood(
            frame[frame.branch == branch], columns, dates, refs, local)
        full[branch] = responses[:, -1]
        fits = [explain(X, y) for y in responses]
        matrix = np.array([fit[:3] for fit in fits])
        for i, (date, y, fit) in enumerate(zip(dates, responses, fits, strict=True)):
            for j, column in enumerate(columns):
                weekly.append(dict(market=market, date=date, branch=branch, input=field(column),
                                   masks=len(X), baseline=y[0], prediction=y[-1],
                                   SHAP=fit[0][j], LIME=fit[1][j], delta_r2=fit[2][j],
                                   lime_r2=fit[3], regression_r2=fit[4]))

        # Figures 04 and 06 normalize within a single method and branch.
        for k, method in enumerate(METHODS):
            values = abs(matrix[:, k, :])
            point = share(values.mean(axis=0))
            if is_group:
                boot = share(values[draws].mean(axis=1))
                lo, hi = np.quantile(boot, [.025, .975], axis=0)
            for j, column in enumerate(columns):
                overall.append(dict(market=market, branch=branch, input=field(column), method=method,
                                    share_pct=point[j], lower_pct=lo[j] if is_group else None,
                                    upper_pct=hi[j] if is_group else None))

        # Figures 05 and 07 keep ARIMAX on the raw scale. Only the residual
        # contributions are converted into corrections using the signed beta.
        factor = 1.0 if branch == "ARIMAX" else params["chronos_weight"]
        sh, lm, sr, _, _ = explain(X_all, chosen)
        for j, column in enumerate(columns):
            detail.append(dict(market=market, date=dates[local], branch=branch, input=field(column),
                               masks=len(X_all), observed_change=delta[local], multiplier=factor,
                               baseline=chosen[0]*factor, prediction=chosen[-1]*factor,
                               SHAP=sh[j]*factor, LIME=lm[j]*factor, regression_pct=share(sr)[j]))

    # Reassemble each unperturbed price as an independent check of the units.
    prev = data["y"][START-1:END-1]
    change = (full["ARIMAX"] * params["change_scale"] if market == "hog"
              else full["ARIMAX"] - prev)
    price = (prev + params["base_weight"] * change
             + params["inertia_weight"] * data["delta"][START-1:END-1]
             + params["chronos_weight"] * full["Chronos"])
    np.testing.assert_allclose(price, reference, rtol=0, atol=1e-4)
    for family in ("g2", "g3"):
        np.testing.assert_allclose(full[family], full["Chronos"], rtol=0, atol=1e-6)
    return {"weekly": pd.DataFrame(weekly), "global": pd.DataFrame(overall),
            "local": pd.DataFrame(detail)}
