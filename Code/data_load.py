"""Read weekly prices and features using exogenous information available before each forecast week."""
import numpy as np
import pandas as pd
from settings import RAW

# ============================================
# 1. Market-specific columns and feature order
# ============================================
FINAL_SENTIMENT_FILE = RAW / "final_sentiment.csv"

# The tuple holds price, economic variables, activity series and sentiment.
# Preserve each market's topic order when selecting columns by name.
PRICE_COLUMNS = {
    "chicken": ("chicken_price", ["epc1_c"], ["bpc1_c", "bpc2_c", "bpc3_c", "bpc5_c"],
                ["cp_fmsi_" + x for x in ("pc", "sc", "cp", "dr", "pr", "dc", "ie", "ee")]),
    "hog": ("weekly average hog futures prices", ["EPC1_H"], ["bPC1_h", "bPC2_h", "bPC3_h", "bPC4_h"],
            ["hfp_fmsi_" + x for x in ("pc", "sc", "dc", "cp", "dr", "pr", "ie", "ee")]),
}


# =================================================
# 2. Weekly alignment of the final sentiment series
# =================================================
def adjusted_sentiment(target, weeks):
    columns = PRICE_COLUMNS[target][-1]
    sheet = pd.read_csv(FINAL_SENTIMENT_FILE, float_precision="round_trip")
    sheet.index = pd.to_datetime(sheet.iloc[:, 0], errors="raise").dt.strftime("%Y-%m-%d")
    if not sheet.index.is_unique or set(sheet.index) != set(weeks):
        raise ValueError("Sentiment weeks must match the price calendar exactly.")
    # For example, the input field HFP_FSI_PC supplies the model channel hfp_fmsi_pc.
    values = sheet.loc[list(weeks), [name.replace("fmsi", "fsi").upper() for name in columns]].astype(float)
    values.columns = columns
    if not (values.ge(0).all().all() and values.le(100).all().all()):
        raise ValueError("Sentiment scores must be present and in [0, 100].")
    return values.reset_index(drop=True)


# ======================
# 3. Hog workbook import
# ======================
def load_hog_weekly(path):
    """Read the frozen sheet, ignoring only entirely blank trailing rows."""
    # Sheet1 stores the header on the second row. Keep interior rows so a gap
    # in the weekly series is visible to the calendar checks below.
    table = pd.read_excel(path, sheet_name="Sheet1", header=1, engine="openpyxl")
    blank = table.isna() | table.map(lambda value: isinstance(value, str) and not value.strip())
    populated = np.flatnonzero(~blank.all(axis=1).to_numpy())
    stop = populated[-1] + 1 if populated.size else 0
    return table.iloc[:stop].infer_objects()


# =======================================
# 4. Model inputs at each forecast origin
# =======================================
def load(folder, target, runtime):
    """Lag E and S by one week and difference lagged A. Leave missing values for historical fitting."""
    price, econ, activity, _ = PRICE_COLUMNS[target]
    required = {price, *econ, *activity}
    if target == "chicken":
        table = pd.read_csv(folder / "weekly.csv", float_precision="round_trip")
        dates = pd.to_datetime(table["week"])
    else:
        table = load_hog_weekly(folder / "hog_weekly.xlsx")
        dates = pd.to_datetime(table.iloc[:, 0])

    # Check the complete calendar before applying any positional shifts.
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{target} weekly data missing required columns: {sorted(missing)}")
    if len(table) != runtime["total_weeks"] or dates.isna().any() or not dates.is_unique or not (
        dates.diff().iloc[1:] == pd.Timedelta(days=7)
    ).all():
        raise ValueError("Unexpected row count or dates not spaced exactly seven days apart.")
    y = table[price].to_numpy(float)
    if not np.isfinite(y).all() or np.any(y == 0):
        raise ValueError("Relative errors require finite nonzero prices.")
    weeks = dates.dt.strftime("%Y-%m-%d").to_numpy()
    start, stop = runtime["test_start"], runtime["test_end_exclusive"]
    if weeks[start] != runtime["test_first_date"] or weeks[stop - 1] != runtime["test_last_date"]:
        raise ValueError("Test dates and indices disagree. Check runtime.json.")

    # For week t, E and S use t-1, while A uses activity[t-1] - activity[t-2].
    # The leading missing change keeps delta indexed by the original week.
    return {
        "week": weeks, "y": y, "delta": np.r_[np.nan, np.diff(y)],
        "E": table[econ].shift(1).to_numpy(float),
        "A": table[activity].shift(1).diff().to_numpy(float),
        "S": adjusted_sentiment(target, weeks).shift(1).to_numpy(float),
    }
