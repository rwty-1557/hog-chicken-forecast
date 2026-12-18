"""Roll ARIMAX one step at a time and fit preprocessing on the available history."""
import warnings
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX


# =====================================
# 1. Fit acceptance and rolling history
# =====================================
class ConvergenceError(RuntimeError):
    """No configured optimizer yielded an acceptable fit."""


def arimax_point(data, t, order, window, economic, protocol):
    """Apply the specified differencing order and forecast the series on its input scale."""
    # At origin t, window 0 uses all prior observations. A positive window
    # limits both the response and the exogenous fit to the same dates.
    left = max(0,t-window) if window else 0
    y = data["y"][left:t]
    x = query = None
    if economic:
        # Fit the imputer and scaler on historical rows, then apply them to the
        # already lagged covariates supplied for the forecast week.
        imputer = SimpleImputer(strategy="median",keep_empty_features=True)
        scaler = StandardScaler()
        x = scaler.fit_transform(imputer.fit_transform(data["E"][left:t]))
        query = scaler.transform(imputer.transform(data["E"][t:t+1]))

    # ============================================
    # 2. Model specification and optimizer retries
    # ============================================
    # Include an intercept for an undifferenced series. Return a forecast on
    # the scale of the supplied response, which can be a level or a change.
    model = SARIMAX(y,exog=x,order=tuple(order),trend="c" if order[1]==0 else "n",
                    enforce_stationarity=False,enforce_invertibility=False)
    previous = None
    failures = []
    for method, steps, restart in protocol["arimax_fit_attempts"]:
        # Only restart attempts reuse the most recent finite parameter estimate.
        options = {"start_params":previous} if restart and previous is not None else {}
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = model.fit(method=method,maxiter=steps,disp=False,**options)
            point = float(np.asarray(fit.forecast(1,**({"exog":query} if economic else {})))[0])
            grad = float(np.max(np.abs(fit.mle_retvals.get("gopt",[np.nan]))))
            if np.isfinite(fit.params).all():
                previous = fit.params
            # Accept a fit only when the optimizer, likelihood, forecast and gradient
            # all pass the configured checks.
            if (fit.mle_retvals.get("converged",False) and np.isfinite(point)
                and np.isfinite(fit.llf) and grad <= protocol["arimax_gradient_limit"]):
                return {"value":point,"train_left":left,"train_right":t-1,
                        "optimizer":method,"gradient":grad}
            failures.append(f"{method}:gradient={grad:.3g}")
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures.append(f"{method}:{exc}")
    # Validation.py handles this exception at the training-window level.
    raise ConvergenceError(f"ARIMAX failed to converge at t={t}, order={order}, window={window}, exogenous={economic}: "+ ";".join(failures))
