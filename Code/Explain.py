"""Compute and verify the numerical explanations behind Figures 04-07."""
import argparse

from settings import NAMES, RESULTS, DATA, RUNTIME, START, END, data_dir, output_root, read
from Execution import PROPOSED
from checkpoints import atomic
from data_load import load
from Explainability.Summary import summarize
import pandas as pd
import numpy as np

# ==============================================
# 1. Reference files and verification tolerances
# ==============================================
REFERENCE = RESULTS / "Explainability"
REPLAY_ATOL = 1e-8
REBUILD_ATOL = 1e-4
SHARE_ATOL_PP = 0.01


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


# ==================================================
# 2. Comparison against the frozen numerical results
# ==================================================
def verify(actual, expected, rebuilt):
    """Check all labels, dates, exact mask counts and numerical values."""
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    if len(actual) != len(expected):
        raise ValueError("Unexpected explanation row count.")
    for key in expected.columns:
        if key == "masks" or not pd.api.types.is_numeric_dtype(expected[key]):
            np.testing.assert_array_equal(actual[key].to_numpy(), expected[key].to_numpy())
            continue
        # Fresh CPU inference may introduce small differences, especially
        # in normalized shares. A stored-response replay should agree more closely.
        tolerance = (SHARE_ATOL_PP if key.endswith("_pct") else REBUILD_ATOL) if rebuilt else REPLAY_ATOL
        np.testing.assert_allclose(actual[key], expected[key], atol=tolerance, rtol=0,
                                   equal_nan=True, err_msg=key)


def save(frame, path):
    atomic(path, lambda f: frame.to_csv(f, index=False))


# ====================================================
# 3. Single-market replay or full model reconstruction
# ====================================================
def run(market, rebuilt):
    """Recompute one market and check every reported group and channel."""
    # Align the complete test calendar to the proposed model.
    key = PROPOSED[market]
    data = load(data_dir(market), market, RUNTIME)
    params = read(market + "_final.json")
    records = read_csv(RESULTS / "weekly.csv")
    ref = records[records.row_id == key].sort_values("date")
    np.testing.assert_array_equal(ref.date.to_numpy(), data["week"][START:END])
    np.testing.assert_allclose(ref.actual, data["y"][START:END], rtol=0, atol=1e-12)
    out = output_root() / "explainability" / ("rebuilt" if rebuilt else "replay")
    print(f"{key} {market} | {len(ref)} weeks | {out.name}", flush=True)

    # Use archived responses or run all counterfactuals from model inputs.
    file = market + "_coalitions.csv"
    stored = read_csv(REFERENCE / file)
    if rebuilt:
        if not (DATA / "chronos2/model.safetensors").is_file():
            raise SystemExit("Rebuilding requires the local Chronos-2 weights. See README.md.")
        from Explainability.Coalitions import rebuild
        frame = rebuild(market, data, params, ref.forecast.to_numpy())
        keys = ["date", "branch", "reference_date", "mask"]
        frame = frame.sort_values(keys).reset_index(drop=True)
        save(frame, out / file)
        pd.testing.assert_frame_equal(frame[keys], stored[keys])
        error = abs(frame.response - stored.response).max()
        print(f"Maximum absolute response difference: {error:.3g}", flush=True)
        np.testing.assert_allclose(frame.response, stored.response, rtol=0, atol=REBUILD_ATOL)
    else:
        frame = stored

    # Recalculate all three methods, the local case and global intervals.
    tables = summarize(market, params, data, ref.forecast.to_numpy(), frame)
    for name, table in tables.items():
        filename = f"{market}_{name}.csv"
        save(table, out / filename)
        verify(table, read_csv(REFERENCE / filename), rebuilt)
    case = tables["local"].date.iloc[0]
    print(f"{key} verified | {len(frame)} responses | local week {case} | {out}", flush=True)


# ============================================
# 4. Market selection and command-line options
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*NAMES, "all"), default="all")
    parser.add_argument("--rebuild", action="store_true",
                        help="Refit rolling ARIMAX and rerun the Chronos-2 perturbations.")
    args = parser.parse_args()
    for name in sorted(NAMES) if args.target == "all" else (args.target,):
        run(name, args.rebuild)
