"""Reproduce the training diagnostics and rolling order comparison in Appendix C.

Run from the project root with python Code/Order_Check.py. The training screen
covers 16 specifications per market. Only the six published candidates have
stored Chronos-2 responses for the subsequent validation experiment.
"""
from settings import INTERMEDIATE, NAMES, RUNTIME, RESULTS, output_root
from Search_Inputs import inputs
from Validation import cfg, loss, run
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX


# =======================================================
# 1. Fit only the history available at the forecast origin
# =======================================================
def fit_at(data, t, order, constrained):
    """Standardize the lagged economic PC and apply the published optimizer checks."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    x = scale.fit_transform(imputer.fit_transform(data["E"][:t]))
    spec = SARIMAX(data["y"][:t], exog=x, order=tuple(map(int, order)), trend="n",
                   enforce_stationarity=constrained, enforce_invertibility=constrained)
    previous = None
    for method, steps, restart in RUNTIME["arimax_fit_attempts"]:
        options = {"start_params": previous} if restart and previous is not None else {}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = spec.fit(method=method, maxiter=steps, disp=False, **options)
            if not np.isfinite(fit.params).all():
                continue
            previous = fit.params
            gradient = np.max(np.abs(fit.mle_retvals.get("gopt", [np.nan])))
            if not (fit.mle_retvals["converged"] and np.isfinite(fit.llf)
                    and gradient <= RUNTIME["arimax_gradient_limit"]):
                continue
            if constrained:
                return fit, None
            query = scale.transform(imputer.transform(data["E"][t:t + 1]))
            point = float(fit.forecast(1, exog=query)[0])
            if np.isfinite(point):
                return fit, point
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
    raise RuntimeError(f"No accepted estimate for {order} at week {t}")


def roots_ok(fit):
    """An empty AR or MA polynomial has no roots to check."""
    roots = np.r_[np.abs(fit.arroots), np.abs(fit.maroots)]
    return bool(np.all(roots > 1))


# ===========================================================
# 2. Compare training likelihoods on a common effective sample
# ===========================================================
def screen(market, data):
    rows = []
    for p, q in itertools.product(range(4), repeat=2):
        order = f"{p}1{q}"
        row = dict(market=market, order=f"({p},1,{q})", candidate=order in cfg["orders"][market])
        rows.append(row)
        try:
            fit, _ = fit_at(data, 201, order, True)
        except RuntimeError:
            row["status"] = "fit rejected"
            continue
        if not roots_ok(fit):
            row["status"] = "root check failed"
            continue
        if fit.nobs_effective != 200:
            raise ValueError("Information criteria require 200 effective observations.")
        row.update(status="accepted", n=200, AIC=fit.aic, BIC=fit.bic)
    table = pd.DataFrame(rows)
    for metric in ("AIC", "BIC"):
        winner = table.loc[table[metric].idxmin()]
        print(market, metric, winner.order, round(winner[metric], 2), flush=True)
        if not winner.candidate:
            raise ValueError("The training optimum is outside the published shortlist.")
    return table


# ============================================================
# 3. Refit the six candidates and replay the hybrid comparison
# ============================================================
def compare(market, data, table):
    # Validation.run repeats both within-order learning stages, compares
    # their uncapped losses outside Q-learning and then selects final topics.
    selected = run(market)
    folder = output_root() / "validation"
    results = pd.read_csv(folder / f"{market}_orders.csv", dtype={"order": str},
                          float_precision="round_trip").set_index("order")
    rows = []
    for order in cfg["orders"][market]:
        tag = market + order
        label = "(" + ",".join(order) + ")"
        stat = table.loc[table.order == label].iloc[0]
        if stat.status != "accepted":
            raise ValueError(f"{tag} failed the training screen.")
        # The rolling fit uses the forecast specification in Predict/ARIMAX.py.
        # Its errors at the first origin supply the training diagnostic.
        points, passed = [], 0
        for t in range(201, 230):
            fit, point = fit_at(data, t, order, False)
            passed += int(roots_ok(fit))
            points.append(point)
            if t == 201:
                innovations = fit.filter_results.standardized_forecasts_error[0, fit.loglikelihood_burn:]
                lb = acorr_ljungbox(innovations, lags=[10, 20], model_df=int(order[0]) + int(order[2]),
                                    return_df=True).lb_pvalue
        with np.load(INTERMEDIATE / "validation" / (tag + "_responses.npz"), allow_pickle=False) as src:
            np.testing.assert_allclose(points, src["level"][-29:], rtol=0, atol=1e-7)
        target = data["y"][201:230]
        ape = 100 * np.abs(target - points) / target
        row = results.loc[order]
        rows.append(dict(market=market, order=label, AIC=stat.AIC, BIC=stat.BIC,
                         LB10_p=lb.loc[10], LB20_p=lb.loc[20], rolling_root_passes=passed,
                         base_MAPE_pct=ape.mean(), base_J=loss(ape), hybrid_J=row.joint_loss,
                         enumeration_J=row.audit_loss, selected=list(map(int, order)) == selected["order"]))
    return rows


def main():
    folder = output_root() / "validation"
    folder.mkdir(exist_ok=True, parents=True)
    screens, rows = [], []
    for market in NAMES:
        data = inputs(market)
        table = screen(market, data)
        screens.append(table)
        rows.extend(compare(market, data, table))
    pd.concat(screens, ignore_index=True).to_csv(folder / "order_screen.csv", index=False)
    actual = pd.DataFrame(rows)
    actual.to_csv(folder / "order_comparison.csv", index=False)
    print(actual.to_string(index=False))
    # Read the published table only after every selection and fit is complete.
    reference = pd.read_csv(RESULTS / "order_comparison.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(actual, reference, rtol=0, atol=1e-6)
    print("Verified the six order comparisons in Appendix C.")


if __name__ == "__main__":
    main()
