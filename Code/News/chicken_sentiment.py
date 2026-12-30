"""Rebuild the eight chicken sentiment channels from the archived articles."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import ROOT, output_root

# 1. Reference calendar and ordered topic vocabulary
# The vocabulary contains the literal search strings used in the news corpus.
SOURCE = ROOT / "Data/01_raw/news/chicken_news.csv"
REFERENCE = ROOT / "Data/02_intermediate/weekly/04_chicken_g3_news_sentiment.csv"
START_WEEK, END_WEEK = "2021-01-11", "2026-07-19"
FIELDS = ("price_quotation", "supply_capacity", "demand_consumption", "cost_profit",
          "disease_risk", "policy_regulation", "industry_expectations", "emergency_events")
VOCAB = json.loads((ROOT / "Data/01_raw/lexicons/chicken.json").read_text(encoding="utf-8"))
DIMENSIONS = VOCAB["dimensions"]
NEGATION = VOCAB["negation"]
INTENSIFY = VOCAB["intensify"]
WEAKEN = VOCAB["weaken"]
GENERAL_POS = VOCAB["general_pos"]
GENERAL_NEG = VOCAB["general_neg"]
if tuple(item["name"] for item in DIMENSIONS) != FIELDS:
    raise ValueError("The chicken topic order does not match the weekly fields.")


# 2. Clean and score each article independently for each topic.
def clean_text(text) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", "", text)


def score_dim(text: str, dim: dict) -> float:
    # Only topic matches enter the weekly denominator.
    dim_words = dim["pos"] + dim["neg"] + dim["ann_keywords"]
    if not any(w in text for w in dim_words):
        return np.nan

    # Search a three-character neighborhood for negation and intensity.
    pos_score = 0.0
    neg_score = 0.0
    for w in dim["pos"]:
        idx = 0
        while True:
            p = text.find(w, idx)
            if p < 0:
                break
            window = text[max(0, p - 3): p + len(w) + 3]
            if any(n in window for n in NEGATION):
                neg_score += 1.0
            else:
                if any(i in window for i in INTENSIFY):
                    pos_score += 1.5
                elif any(k in window for k in WEAKEN):
                    pos_score += 0.6
                else:
                    pos_score += 1.0
            idx = p + len(w)
    for w in dim["neg"]:
        idx = 0
        while True:
            p = text.find(w, idx)
            if p < 0:
                break
            window = text[max(0, p - 3): p + len(w) + 3]
            if any(n in window for n in NEGATION):
                pos_score += 1.0
            else:
                if any(i in window for i in INTENSIFY):
                    neg_score += 1.5
                elif any(k in window for k in WEAKEN):
                    neg_score += 0.6
                else:
                    neg_score += 1.0
            idx = p + len(w)

    # General cues contribute once per term, after topical scoring.
    for w in GENERAL_POS:
        if w in text:
            pos_score += 0.3
    for w in GENERAL_NEG:
        if w in text:
            neg_score += 0.3

    total = pos_score + neg_score
    if total == 0:
        return 3.0
    ratio = pos_score / total
    score = 1.0 + 4.0 * ratio
    if any(w in text for w in dim["ann_keywords"]):
        score = 3.0 + (score - 3.0) * 1.2
    return float(np.clip(score, 1.0, 5.0))


def to_index0_100(avg_1_5: float) -> float:
    return (avg_1_5 - 1.0) / 4.0 * 100.0


def smooth_series(raw: pd.Series):
    # Use observed weekly means only. Never backfill from a later week.
    past = raw.shift(1)
    return (raw.fillna(past.rolling(2, min_periods=1).mean())
               .fillna(past.rolling(4, min_periods=1).mean()).fillna(3.0))


# 3. Aggregate by Monday and fill only missing topic means.
def extract():
    frame = pd.read_csv(SOURCE, encoding="gb18030", encoding_errors="replace",
                        engine="python", on_bad_lines="skip")
    frame.columns = frame.columns.str.strip()
    if len(frame) != 10062:
        raise ValueError("Expected 10,062 records in the reference chicken corpus")
    dates = pd.to_datetime(frame["published_at"], errors="coerce")
    text = (frame["title"].fillna("") + "\u3002" + frame["body"].fillna("")).map(clean_text)
    monday = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.normalize()
    calendar = pd.date_range(START_WEEK, END_WEEK, freq="W-MON", name="week")
    scores = pd.DataFrame({
        field: [score_dim(article, dim) for article in text]
        for field, dim in zip(FIELDS, DIMENSIONS, strict=True)
    })
    weekly = scores.groupby(monday).mean().reindex(calendar)
    print(f"Missing topic-weeks before past-only imputation: {weekly.isna().sum().sum()}")
    # Retain the archived six-decimal precision before filling missing observations.
    observed = weekly.apply(to_index0_100).round(6)
    return ((observed / 25 + 1).apply(smooth_series).apply(to_index0_100)).round(6)


# 4. Validate the serialized dates and values against the frozen weekly input.
def main():
    result = extract()
    dest = output_root() / "news/chicken" / REFERENCE.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest, encoding="utf-8-sig", index_label="week")
    options = dict(encoding="utf-8-sig", float_precision="round_trip")
    pd.testing.assert_frame_equal(pd.read_csv(dest, **options),
                                  pd.read_csv(REFERENCE, **options), check_exact=True)
    print(f"Verified {result.size} values across {len(result)} weeks -> {dest}")


if __name__ == "__main__":
    main()
