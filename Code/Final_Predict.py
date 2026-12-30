"""Weekly benchmark, residual forecast and bounded incremental news correction."""
import argparse
import sys
from settings import NAMES, RUNTIME, START, DATA, read
from Predict import ARIMAX, Chronos2
import numpy as np
from Execution import PROPOSED, execute


# 1. Expanding price benchmark. d=1 is applied inside SARIMAX only.
def benchmark(data, params, runtime, end):
    y = data["y"][:end]
    base = np.full(end, np.nan)
    for t in range(104, end):
        level = ARIMAX.arimax_point(data, t, params["order"], 0, True, runtime)["value"]
        base[t] = y[t-1] + params["s"] * (level - y[t-1])
    return base, y - base


# 2. Predict historical errors from the four attention PCs and selected news.
def branch(data, params, runtime, end, errors, mask):
    keep = [i for i in range(8) if (mask >> i) & 1]
    cov = np.column_stack([data["A"], data["S"][:, keep]])
    raw = np.full(end, np.nan)
    for start, stop in [(149, 201), (201, 230), (230, end)]:
        for i in range(start, stop, 16):
            j = min(i + 16, stop)
            raw[i:j] = Chronos2.predict_block(DATA / "chronos2", errors, cov, 104,
                                              params["context"], i, j, runtime)
    beta = np.ones(end)
    if params["rule"] == 7:
        # A directional slope is used only when eight matching observations exist.
        def slope(x, y):
            return np.clip(x @ y / max(x @ x, 1e-14), -1., 1.)
        for t in range(201, end):
            x, e = raw[t-52:t], errors[t-52:t]
            same = np.sign(x) == np.sign(raw[t])
            beta[t] = slope(x, e)
            if same.sum() >= 8:
                beta[t] = (beta[t] + slope(x[same], e[same])) / 2
    return raw, beta, raw * beta


# 3. Keep the no-news correction intact. Only the difference is bounded.
def predict(data, params, runtime, first, end, checkpoint):
    base, errors = benchmark(data, params, runtime, end)
    prev = data["y"][first-1:end-1]
    _, _, zero = branch(data, params, runtime, end, errors, 0)
    raw, beta, selected = branch(data, params, runtime, end, errors, params["mask"])
    bound = params["cap"] * prev
    news = np.minimum(np.maximum(selected[first:] - zero[first:], -bound), bound)
    corrected = zero[first:] + news
    return dict(previous=prev, base_change=base[first:]-prev, base=base[first:],
                residual=raw[first:], beta=beta[first:], no_news=zero[first:],
                bound=bound, news=news, correction=corrected, forecast=base[first:]+corrected)


# 4. Write test paths and component estimates.
def run(market, smoke=False):
    params = read(market + "_final.json")

    # predict combines the ARIMAX base, bounded Chronos-2 correction.
    # Seed 0 identifies the single forecast path in the common output format.
    def proposed(data, end, cache):
        parts = predict(data, params, RUNTIME, START, end, cache)
        return {0: parts["forecast"]}, parts

    # Execution writes the weekly forecast, metrics and the component breakdown.
    return execute(PROPOSED[market], market, proposed, smoke)


# ===========================================
# 5. Market selection and two-week smoke test
# ===========================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*NAMES, "all"))
    parser.add_argument("--smoke", action="store_true", help="Run the first two test weeks only.")
    args = parser.parse_args()
    target = args.target
    # Prompt only in an interactive terminal. A smoke test defaults to both markets.
    if target is None and sys.stdin.isatty() and not args.smoke:
        selected = input("1. Chicken    2. Hog futures    3. Both [3]: ").strip() or "3"
        target = {"1": "chicken", "2": "hog", "3": "all"}.get(selected)
        if target is None:
            parser.error("Choose 1, 2 or 3.")
    for market in sorted(NAMES) if target in (None, "all") else (target,):
        run(market, args.smoke)


if __name__ == "__main__":
    main()
