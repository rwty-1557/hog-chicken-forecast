"""Run the proposed ARIMAX and Chronos-2 residual forecast for one or both markets."""
import argparse
import sys
from settings import NAMES, RUNTIME, START, read
from Components import Residual
from Execution import PROPOSED, execute


# ========================================================
# 1. Proposed forecasts for hog futures and chicken prices
# ========================================================
# From the project root, run python Code/Final_Predict.py --target all
# T6-06 uses hog_final.json and T6-12 uses chicken_final.json.
def run(market, smoke=False):
    params = read(market + "_final.json")

    # Residual.predict combines the ARIMAX base, inertia and Chronos-2 correction.
    # Seed 0 identifies the single forecast path in the common output format.
    def proposed(data, end, cache):
        parts = Residual.predict(data, params, RUNTIME, START, end, cache)
        return {0: parts["forecast"]}, parts

    # Execution writes the weekly forecast, metrics and the component breakdown.
    return execute(PROPOSED[market], market, proposed, smoke)


# ===========================================
# 2. Market selection and two-week smoke test
# ===========================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*NAMES, "all"))
    parser.add_argument("--smoke", action="store_true", help="Run the first two test weeks only.")
    args = parser.parse_args()
    target = args.target
    # Prompt only in an interactive terminal. A smoke test defaults to both markets.
    if target is None and sys.stdin.isatty() and not args.smoke:
        selected = input("1. Hog futures    2. Chicken    3. Both [3]: ").strip() or "3"
        target = {"1": "hog", "2": "chicken", "3": "all"}.get(selected)
        if target is None:
            parser.error("Choose 1, 2 or 3.")
    for market in NAMES if target in (None, "all") else (target,):
        run(market, args.smoke)


if __name__ == "__main__":
    main()
