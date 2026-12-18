"""Export review copies of the model-ready weekly inputs, preserving missing values."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "Code"))
import csv

from settings import ROOT, data_dir, output_root, read
from data_load import PRICE_COLUMNS, load

# ===========================================
# 1. Weekly split boundaries and market order
# ===========================================
# Run python datacreate.py to write outputs/data_exports/.
# Each interval includes its first index and excludes its last index.
# The forecasting scripts read Data/ directly, so these exports are optional.
SPLITS = {"train": (0, 201), "validation": (201, 230), "test": (230, 288)}
MARKETS = ("hog", "chicken")
RUNTIME = "runtime.json"


# ============================================
# 2. CSV export for reviewing the input matrix
# ============================================
def write_rows(path, fields, rows):
    """Write a model-input snapshot with empty fields for missing values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(fields)
        writer.writerows(rows)


# ======================================
# 3. Build one aligned matrix per market
# ======================================
def main():
    """Read the frozen input files and write same-schema split and sample CSV files."""
    import numpy as np

    config = read(RUNTIME)
    if tuple(config[key] for key in ("test_start", "test_end_exclusive", "total_weeks")) != (230,288,288):
        raise ValueError("The supplied split review presumes the frozen 288-week runtime.")
    for market in MARKETS:
        data = load(data_dir(market), market, config)
        # Match the column names to the E, A and S channel order in data_load.py.
        _, econ, activity, sentiment = PRICE_COLUMNS[market]
        fields = ["week", "price_cny_per_kg",
                  *[f"g1_{key.lower()}_lag1" for key in econ],
                  *[f"g2_{key.lower()}_lag1_diff" for key in activity],
                  *[f"g3_{key.rsplit('_',1)[-1]}_lag1" for key in sentiment]]
        # The price in row t is the response. The exogenous inputs already carry their lags.
        design = np.column_stack([data[key] for key in ("y", "E", "A", "S")])
        rows = [(date, *("" if not np.isfinite(x) else float(x) for x in row))
                for date, row in zip(data["week"], design, strict=True)]

        # Slice after alignment so the first test week retains its historical inputs.
        out = output_root() / "data_exports"
        for split, (start,end) in SPLITS.items():
            write_rows(out / "processed" / market / f"{split}.csv",fields,rows[start:end])
        # The sample contains the first four test weeks in the same column order.
        write_rows(out / "sample" / market / "sample.csv",fields,rows[230:234])
        print(f"{market}: 201 train, 29 validation, 58 test, 4 sample -> {out}")


if __name__ == "__main__":
    main()
