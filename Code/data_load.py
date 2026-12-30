"""Read weekly prices and apply the specified lags to the supplied feature series."""
import numpy as np
import pandas as pd
from settings import INTERMEDIATE, SPLITS

# ============================================
# 1. Market-specific columns and feature order
# ============================================
WEEKLY = INTERMEDIATE / "weekly"
WEEKLY_FILES = {
    "chicken": ("01_chicken_g0_price.csv", "02_chicken_g1_economic.csv",
                "03_chicken_g2_public_attention.csv", "04_chicken_g3_news_sentiment.csv"),
    "hog": ("05_hog_g0_price.csv", "06_hog_g1_economic.csv",
            "07_hog_g2_public_attention.csv", "08_hog_g3_news_sentiment.csv"),
}
TOPICS = {
    "pc": "price_quotation", "sc": "supply_capacity",
    "dc": "demand_consumption", "cp": "cost_profit",
    "dr": "disease_risk", "pr": "policy_regulation",
    "ie": "industry_expectations", "ee": "emergency_events",
}

# Keep the identifiers used in the published splits and explanation tables.
# The tuple holds price, economic variables, activity series and sentiment.
# Preserve each market's topic order when selecting columns by name.
PRICE_COLUMNS = {
    "chicken": ("chicken_price", ["epc1_c"], ["bpc1_c", "bpc2_c", "bpc3_c", "bpc5_c"],
                ["cp_fmsi_" + x for x in ("pc", "sc", "dc", "cp", "dr", "pr", "ie", "ee")]),
    "hog": ("weekly average hog futures prices", ["EPC1_H"], ["bPC1_h", "bPC2_h", "bPC3_h", "bPC4_h"],
            ["hfp_fmsi_" + x for x in ("pc", "sc", "dc", "cp", "dr", "pr", "ie", "ee")]),
}


# ==================================================
# 2. Read one unlagged weekly series or feature group
# ==================================================
def read_group(filename, columns, calendar):
    """Validate the schema and week keys before applying any time shift."""
    path = WEEKLY / filename
    frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    expected = {"week", *columns}
    if set(frame.columns) != expected:
        raise ValueError(f"{filename}: expected columns {sorted(expected)}")
    frame = frame.set_index("week")
    if not frame.index.is_unique or set(frame.index) != set(calendar):
        raise ValueError(f"{filename}: expected one observation per Monday on the study calendar")
    # Dates and names, not the order of rows or columns, determine the model inputs.
    block = frame.loc[calendar, columns].astype(float)
    if not np.isfinite(block.to_numpy()).all():
        raise ValueError(f"{filename}: missing or non-finite weekly values")
    return block


# ====================================================
# 3. Map the readable CSV fields to model channel order
# ====================================================
def align_weekly(target, runtime):
    """Rebuild the final design from four weekly files for one market."""
    price_file, economic_file, attention_file, sentiment_file = WEEKLY_FILES[target]
    calendar = pd.date_range("2021-01-11", periods=runtime["total_weeks"], freq="W-MON")
    weeks = calendar.strftime("%Y-%m-%d").tolist()
    start, stop = runtime["test_start"], runtime["test_end_exclusive"]
    if weeks[start] != runtime["test_first_date"] or weeks[stop - 1] != runtime["test_last_date"]:
        raise ValueError("Test dates and indices disagree. Check runtime.json.")

    # Chicken uses attention components 1, 2, 3 and 5. Both markets display
    # the same eight sentiment topics in the same order.
    sentiment = PRICE_COLUMNS[target][-1]
    components = (1, 2, 3, 4) if target == "hog" else (1, 2, 3, 5)
    attention_fields = [f"attention_pc{index}" for index in components]
    sentiment_fields = [TOPICS[name.rsplit("_", 1)[-1]] for name in sentiment]
    price = read_group(price_file, ["price_cny_per_kg"], weeks)
    economic = read_group(economic_file, ["economic_pc1"], weeks)
    attention = read_group(attention_file, attention_fields, weeks)
    scores = read_group(sentiment_file, sentiment_fields, weeks)
    y = price["price_cny_per_kg"].to_numpy()
    if np.any(y == 0):
        raise ValueError(f"{price_file}: relative errors require nonzero prices")
    if not scores.ge(0).all().all() or not scores.le(100).all().all():
        raise ValueError(f"{sentiment_file}: expected scores in [0, 100]")

    # ===============================================
    # 4. Apply the lags before splitting the calendar
    # ===============================================
    # At week t use E and S at t-1 and the change A[t-1] minus A[t-2].
    # Keep the leading missing values for history-only preprocessing.
    return {
        "week": np.asarray(weeks), "y": y, "delta": np.r_[np.nan, np.diff(y)],
        "E": economic.shift(1).to_numpy(),
        "A": attention.shift(1).diff().to_numpy(),
        "S": scores.shift(1).to_numpy(),
    }


# =========================================================
# 5. Read the six model-ready splits without applying new lags
# =========================================================
def fields_for(target):
    _, econ, activity, sentiment = PRICE_COLUMNS[target]
    return ["week", "price_cny_per_kg",
            *[f"g1_{key.lower()}_lag1" for key in econ],
            *[f"g2_{key.lower()}_lag1_diff" for key in activity],
            *[f"g3_{key.rsplit('_', 1)[-1]}_lag1" for key in sentiment]]


def load(folder, target, runtime):
    """Concatenate the frozen train, validation and test rows in chronological order."""
    fields = fields_for(target)
    frames = []
    for split, (first, stop) in SPLITS.items():
        path = folder / f"{split}.csv"
        frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
        if list(frame.columns) != fields or len(frame) != stop - first:
            raise ValueError(f"Check column order and split length in {path}")
        frames.append(frame)
    full = pd.concat(frames, ignore_index=True)
    weeks = full["week"].to_numpy()
    calendar = pd.date_range("2021-01-11", periods=runtime["total_weeks"], freq="W-MON")
    if (not np.array_equal(weeks, calendar.strftime("%Y-%m-%d").to_numpy())
            or weeks[runtime["test_start"]] != runtime["test_first_date"]
            or weeks[runtime["test_end_exclusive"] - 1] != runtime["test_last_date"]):
        raise ValueError(f"{target}: inconsistent weekly calendar or test dates")
    y = full["price_cny_per_kg"].to_numpy(float)
    if not np.isfinite(y).all() or np.any(y == 0):
        raise ValueError("Expected finite nonzero prices.")
    # Use named groups, preserving the exact column order for each market.
    result = {"week": weeks, "y": y, "delta": np.r_[np.nan, np.diff(y)]}
    for group, key in enumerate("EAS", 1):
        block = full.filter(regex=f"^g{group}_").to_numpy(float)
        if np.isinf(block).any():
            raise ValueError(f"{target}: infinite input in g{group}")
        result[key] = block
    return result
