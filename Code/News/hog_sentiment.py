"""Extract weekly hog sentiment from the workbook staged by prepare_news.py."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# 1. Input files, reference calendar and vocabulary
ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = "hog_articles.xlsx"
OUTPUT_EXCEL = "hog_weekly_sentiment.xlsx"
OUTPUT_DETAIL = "hog_article_scores.csv"
START_WEEK = "2021-01-11"
END_WEEK = "2026-07-13"
MA_WINDOW = 2
DIM_WEIGHTS = {
    "price_quotation": 0.22,
    "supply_capacity": 0.2,
    "demand_consumption": 0.16,
    "cost_profit": 0.14,
    "disease_risk": 0.1,
    "policy_regulation": 0.07,
    "industry_expectations": 0.08,
    "emergency_events": 0.03,
}
DIMENSIONS = list(DIM_WEIGHTS)
VOCAB = json.loads((ROOT / "Data/01_raw/lexicons/hog.json").read_text(encoding="utf-8"))
NEG_WORDS = VOCAB["neg_words"]
POS_WORDS = VOCAB["pos_words"]
NEUTRAL_WORDS = VOCAB["neutral_words"]
NEGATION_WORDS = VOCAB["negation_words"]
DEGREE_WORDS = VOCAB["degree_words"]
DIM_KEYWORDS = VOCAB["dim_keywords"]

# 2. Align publication dates to Monday through Sunday
def normalize_date(d):
    if isinstance(d, str):
        try:
            return pd.to_datetime(d).date()
        except (TypeError, ValueError, OverflowError):
            return None
    try:
        return d.date() if hasattr(d, 'date') else d
    except (TypeError, ValueError, OverflowError):
        return None


def week_start(d):
    d = normalize_date(d)
    if d is None:
        return None
    return d - pd.Timedelta(days=d.weekday())


def week_end(d):
    d = normalize_date(d)
    if d is None:
        return None
    return d + pd.Timedelta(days=6 - d.weekday())


# 3. Score only articles mentioning the topic
def score_dimension(text, dim_keywords, neg_words, pos_words, neutral_words,
                    negation_words, degree_words):
    dim_score = 0.0
    hit_count = 0
    text_len = len(text)

    # A topic without a match receives no score.
    dim_hit = False
    for kw in dim_keywords:
        if kw in text:
            dim_hit = True
            break
    if not dim_hit:
        return None

    words_info = []

    for word, weight in neg_words.items():
        for m in re.finditer(re.escape(word), text):
            start, end = m.start(), m.end()
            words_info.append(('neg', weight, start, end))

    for word, weight in pos_words.items():
        for m in re.finditer(re.escape(word), text):
            start, end = m.start(), m.end()
            words_info.append(('pos', weight, start, end))

    for word, weight in neutral_words.items():
        for m in re.finditer(re.escape(word), text):
            start, end = m.start(), m.end()
            words_info.append(('neu', weight, start, end))

    if not words_info:
        return 0.0


    # Inspect ten characters on each side of the matched term.
    for wtype, weight, start, end in words_info:
        ctx_start = max(0, start - 10)
        ctx_end = min(text_len, end + 10)
        context = text[ctx_start:ctx_end]


        # An odd count of distinct negations reverses the sign.
        neg_count = sum(1 for nw in negation_words if nw in context)
        neg_mod = (-1) ** neg_count


        # Apply the first matching intensity modifier in dictionary order.
        deg_mod = 1.0
        for dw, mod in degree_words.items():
            if dw in context:
                deg_mod *= mod
                break

        final_w = weight * neg_mod * deg_mod
        final_w = max(-1.0, min(1.0, final_w))
        dim_score += final_w
        hit_count += 1

    return dim_score / hit_count if hit_count > 0 else 0.0


def score_to_five(score):
    """Map raw scores to 1–5 and encode an unmentioned topic as 0."""
    if score is None:
        return 0
    if score <= -0.6:
        return 1
    elif score <= -0.2:
        return 2
    elif score <= 0.2:
        return 3
    elif score <= 0.6:
        return 4
    else:
        return 5


# 4. Fill missing means with past observations
def moving_average_smooth(series, window=2):
    arr = series.values.astype(float)
    result = arr.copy()
    sources = ["observed"] * len(arr)
    n = len(arr)

    for i in range(n):
        if np.isnan(arr[i]):
            neighbors = []
            for j in range(max(0, i - window), i):
                if not np.isnan(arr[j]):
                    neighbors.append(arr[j])
            if neighbors:
                result[i] = np.mean(neighbors)
                sources[i] = f"past mean (up to {window} weeks)"
            else:
                # Extend the lookback. Use neutral 3 for unobserved topics.
                for j in range(max(0, i - window * 2), i):
                    if not np.isnan(arr[j]):
                        neighbors.append(arr[j])
                result[i] = np.mean(neighbors) if neighbors else 3.0
                sources[i] = (f"past mean (up to {2 * window} weeks)"
                              if neighbors else "neutral (3)")
    return result, sources


# 5. Align filtered row numbers with the score list.
df = pd.read_excel(INPUT_FILE)

df['text'] = df['title'].fillna('') + '\u3002' + df['body'].fillna('')
df['publication_date'] = pd.to_datetime(df['publication_date'])
df['week'] = df['publication_date'].apply(lambda d: pd.Timestamp(week_start(d)))
df['week_end'] = df['publication_date'].apply(lambda d: pd.Timestamp(week_end(d)))

start_dt = pd.to_datetime(START_WEEK).date()
end_dt = pd.to_datetime(END_WEEK).date()
end_dt_full = end_dt + pd.Timedelta(days=6)
df = df[(df['publication_date'].dt.date >= start_dt) & (df['publication_date'].dt.date <= end_dt_full)].reset_index(drop=True)


# 6. Record continuous and ordinal scores for each article.
detail_rows = []

for idx, row in df.iterrows():
    text = str(row['text'])
    scores = {}
    for dim in DIMENSIONS:
        s = score_dimension(
            text,
            DIM_KEYWORDS[dim],
            NEG_WORDS, POS_WORDS, NEUTRAL_WORDS,
            NEGATION_WORDS, DEGREE_WORDS
        )
        scores[dim + '_raw'] = s
        scores[dim] = score_to_five(s)

    detail_rows.append({
        'title': row['title'],
        'publication_date': row['publication_date'],
        'section': row['section'],
        **{dim: scores[dim] for dim in DIMENSIONS},
        **{dim + '_raw': scores[dim + '_raw'] for dim in DIMENSIONS},
        'url': row['url'],
    })

detail_df = pd.DataFrame(detail_rows)
detail_df.to_csv(OUTPUT_DETAIL, index=False, encoding='utf-8-sig')


# 7. Aggregate over the full calendar, including weeks without articles.
week_list = []
current = pd.to_datetime(START_WEEK).date()
end_week_start = pd.to_datetime(END_WEEK).date()
while current <= end_week_start:
    week_list.append((current, current + pd.Timedelta(days=6)))
    current += pd.Timedelta(days=7)

weekly_rows = []
for ws, we in week_list:
    ws_dt = pd.Timestamp(ws)
    mask = (df['week'] == ws_dt)
    week_news = df[mask]
    cnt = len(week_news)

    row = {
        'week': ws.strftime('%Y-%m-%d'),
        'week_end': we.strftime('%Y-%m-%d'),
        'week_range': f"{ws.strftime('%Y-%m-%d')} ~ {we.strftime('%Y-%m-%d')}",
        'article_count': cnt,
        'missing_week': 0 if cnt > 0 else 1,
    }


    # Each article and its score have the same zero-based row number.
    dim_means_raw = {}
    for dim in DIMENSIONS:
        dim_scores = []
        for _, r in week_news.iterrows():
            idx = r.name
            if idx < len(detail_rows) and detail_rows[idx].get(dim + '_raw') is not None:
                dim_scores.append(detail_rows[idx][dim + '_raw'])
        if dim_scores:
            dim_means_raw[dim] = np.mean(dim_scores)
        else:
            dim_means_raw[dim] = np.nan
        row[dim + '_avg'] = np.mean([score_to_five(s) for s in dim_scores]) if dim_scores else np.nan


    # Reweight the composite across the topics present in each week.
    valid_dims = [d for d in DIMENSIONS if not np.isnan(dim_means_raw[d])]
    if valid_dims:
        total_w = sum(DIM_WEIGHTS[d] for d in valid_dims)
        composite_raw = sum(dim_means_raw[d] * DIM_WEIGHTS[d] for d in valid_dims) / total_w
    else:
        composite_raw = np.nan

    row['composite_raw'] = (composite_raw + 1) / 2 * 100 if not np.isnan(composite_raw) else np.nan

    weekly_rows.append(row)

weekly_df = pd.DataFrame(weekly_rows)
missing_count = weekly_df['missing_week'].sum()


# 8. Fill missing weekly means before conversion to index units.
weekly_df['composite_filled'], weekly_df['composite_source'] = moving_average_smooth(
    weekly_df['composite_raw'], window=MA_WINDOW
)

for dim in DIMENSIONS:
    weekly_df[dim + '_filled'], weekly_df[dim + '_source'] = moving_average_smooth(
        weekly_df[dim + '_avg'], window=MA_WINDOW
    )
    weekly_df[dim + '_index'] = (weekly_df[dim + '_filled'] - 1) / 4 * 100

# 9. Export weekly indices, weights and descriptive statistics.
columns = ["week", "week_end", "week_range", "article_count", "missing_week",
           "composite_raw", "composite_filled", "composite_source"]
for dim in DIMENSIONS:
    columns.extend(dim + suffix for suffix in ("_avg", "_filled", "_index", "_source"))

weights = pd.DataFrame({
    "topic": DIMENSIONS,
    "composite_weight": [DIM_WEIGHTS[key] for key in DIMENSIONS],
    "description": [
        "Hog prices and market quotations", "Herd size, supply and capacity",
        "Consumption and demand", "Feed costs and production margins",
        "Animal disease and prevention", "Regulatory and policy measures",
        "Industry expectations", "Unexpected events and disruptions",
    ],
    "score": "1–5 from negative to positive, 3 neutral, 0 unmentioned",
})
values = weekly_df["composite_filled"]
statistics = {
    "Weeks": len(weekly_df),
    "Weeks with news": len(weekly_df) - missing_count,
    "Weeks without news": missing_count,
    "Composite mean": round(values.mean(), 2),
    "Composite maximum": round(values.max(), 2),
    "Composite minimum": round(values.min(), 2),
    "Composite standard deviation": round(values.std(), 2),
    "Smoothing": "Previous two weeks, extended to four if needed",
    "Coverage": "2021-01-11 to 2026-07-19",
    "Scoring": "Weighted lexicon matches with local negation and intensity modifiers",
}
with pd.ExcelWriter(OUTPUT_EXCEL, engine="openpyxl") as writer:
    weekly_df[columns].to_excel(writer, sheet_name="Weekly sentiment", index=False)
    weights.to_excel(writer, sheet_name="Topic weights", index=False)
    pd.DataFrame(list(statistics.items()), columns=["Measure", "Value"]).to_excel(
        writer, sheet_name="Statistics", index=False)
print(f"Wrote {len(detail_rows)} articles and {len(weekly_df)} weeks.")
