"""Rebuild the validation loss grid on indices [201, 230)."""
import argparse
import csv
from itertools import product

from settings import output_root
from settings import NAMES, RAW, data_dir, interval_score, read
from data_load import load
from Components.Chronos2 import predict_block
from Components.ARIMAX import ConvergenceError, arimax_point
import numpy as np

# ===========================================
# 1. Validation interval and residual history
# ===========================================
# FIRST and STOP delimit the 29 scored weeks. WARM sets the first inference
# batch, while FLOOR marks the earliest available residual.
CONFIG = read("q_search.json")
GRID = CONFIG["grid"]
FIRST = CONFIG["validation"]["start"]
STOP = CONFIG["validation"]["end_exclusive"]
WARM = 133  # Align inference batches with the validation runs.
RUN = read("runtime.json")
FLOOR = RUN["residual_start"]
ORDER = CONFIG["fixed"]["arimax_order"]


# ====================================================
# 2. Historical ARIMAX fits and candidate base changes
# ====================================================
def ranked(target):
    # Truncate every array before constructing candidates. Test observations
    # cannot enter any validation fit or score.
    data = {k: v[:STOP].copy() for k, v in load(data_dir(target), target, RUN).items()}
    y, delta, g1 = (data[k] for k in ("y", "delta", "E"))
    price = y[FLOOR-1:STOP-1]
    change = {"y": delta[1:], "E": g1[1:]}
    u = {}
    # A window needs a complete sequence of both level and change fits.
    for window in GRID["window"]:
        try:
            level = np.asarray([arimax_point(data,t,ORDER,window,True,RUN)["value"]
                                for t in range(FLOOR,STOP)]) - price
            diff = CONFIG["fixed"]["change_scale"]*np.asarray([arimax_point(change,t-1,ORDER,window,True,RUN)["value"]
                                  for t in range(FLOOR,STOP)])
        # For chicken, the 52-week level fit failed at index 126 in the reference run.
        # Skipping the whole window left 108 expanding-window candidates.
        except ConvergenceError as error:
            print(target, "Excluded base window",window,error,flush=True)
            continue
        for share in GRID["level_share"]:
            u[window,share] = share*level + (1-share)*diff

    # ============================================
    # 3. Residual inference and validation ranking
    # ============================================
    cov = np.column_stack((data["A"],data["S"]))
    entries = []

    keys = ("window", "level_share", "base_weight", "inertia_weight", "chronos_context", "chronos_weight")
    size = RUN["chronos_block_weeks"]
    for (window,share), base in u.items():
        # Use the unweighted base change to form residuals, as in Residual.predict.
        resid = np.r_[np.full(FLOOR,np.nan),delta[FLOOR:STOP]-base]
        pre = price[FIRST-FLOOR:]
        lagged_delta = delta[FIRST-1:STOP-1]
        for ctx in GRID["chronos_context"]:
            # The slice drops predictions before FIRST while retaining their batch alignment.
            focus = np.asarray([value for a in range(WARM,STOP,size) for value in predict_block(
                RAW/"chronos2",resid,cov,FLOOR,ctx,a,min(a+size,STOP),RUN)])[FIRST-WARM:]
            for alpha,rho,beta in product(GRID["base_weight"], GRID["inertia_weight"], GRID["chronos_weight"]):
                # With zero correction weight, changing context leaves the forecast unchanged.
                # Count this case once per base and inertia setting.
                if beta==0 and ctx != GRID["chronos_context"][0]:
                    continue
                p = (window,share,alpha,rho,ctx,beta)
                h = pre + alpha*base[FIRST-FLOOR:] + rho*lagged_delta + beta*focus
                entries.append(dict(zip(keys, p)) | interval_score(data, h, FIRST, STOP))
    # The parameter tuple provides a deterministic tie break for equal RMSE.
    return sorted(entries, key=lambda row: (row["RMSE"], tuple(row[k] for k in keys)))


# ===================================================
# 4. Write rebuilt rankings for the Q-learning search
# ===================================================
# Run python Code/Validation.py before python Code/Q_Learning.py --rebuilt.
# These rankings stay in outputs/validation, separate from Data/validation.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*NAMES, "all"), default="all")
    args = parser.parse_args()
    folder = output_root() / "validation"
    folder.mkdir(parents=True, exist_ok=True)
    for market in NAMES if args.target == "all" else [args.target]:
        entries = ranked(market)
        if not entries:
            raise RuntimeError("No valid candidates")
        path = folder / CONFIG["ranking_files"][market]
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, ["rank", *entries[0]])
            writer.writeheader()
            writer.writerows({"rank": i, **row} for i, row in enumerate(entries, 1))
        print(market, len(entries), path, flush=True)


if __name__ == "__main__":
    main()
