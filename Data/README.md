# Data dictionary

[Overview](../README.md) · [News extraction](../Code/News/README.md) · [Result columns](../Results/README.md)

**Forecasting starts in [03_final](03_final/).** Each market has three chronological files. [02_intermediate](02_intermediate/) supplies the weekly values from which the six files can be reconstructed and the validation records used for model selection. [01_raw](01_raw/) holds the articles and the two scoring lexicons. The [Chronos-2 directory](chronos2/) contains model assets.

## 1 · Original news

| File | Records | Fields in source order |
| --- | ---: | --- |
| [chicken_news.csv](01_raw/news/chicken_news.csv) | 10,062 | title, published_at, body |
| [hog_news.csv](01_raw/news/hog_news.csv) | 23,009 | article_id, section, title, publication_date, published_at, body_length, body, url |

Only the header row has been translated. The GB18030 records include multiline bodies. Use a CSV reader and replacement decoding for the chicken corpus. Chicken dates come from published_at. For hog futures, publication_date determines the week used for article counts and body_length is the reported character count. After filtering, the article rows and score list both start at zero. [Lexicons](01_raw/lexicons/) contain the original Chinese search terms with English field names.

## 2 · Weekly sources and selection

### Weekly inputs

Open [00_field_guide.csv](02_intermediate/weekly/00_field_guide.csv) first. It lists each field, its meaning, unit, original identifier and corresponding final column. Files 01–04 cover chicken prices and 05–08 cover hog futures prices. Every table uses the same Monday dates. Column names describe the original week, before any forecast lag.

| Group | Chicken | Hog futures | Meaning and use |
| --- | --- | --- | --- |
| g0 | [01 · Price](02_intermediate/weekly/01_chicken_g0_price.csv) | [05 · Price](02_intermediate/weekly/05_hog_g0_price.csv) | `price_cny_per_kg` is the weekly average price in CNY/kg. |
| g1 | [02 · Economy](02_intermediate/weekly/02_chicken_g1_economic.csv) | [06 · Economy](02_intermediate/weekly/06_hog_g1_economic.csv) | `economic_pc1` is the first economic and industrial principal component. |
| g2 | [03 · Attention](02_intermediate/weekly/03_chicken_g2_public_attention.csv) | [07 · Attention](02_intermediate/weekly/07_hog_g2_public_attention.csv) | `attention_pcN` is the Nth principal component of public attention. |
| g3 | [04 · Sentiment](02_intermediate/weekly/04_chicken_g3_news_sentiment.csv) | [08 · Sentiment](02_intermediate/weekly/08_hog_g3_news_sentiment.csv) | Eight weekly sentiment indices on a 0–100 scale. |

**Reading example**  
In file 07, `attention_pc5` is the fifth chicken attention component. For 2025-06-09, subtract the value on 2025-05-26 from that on 2025-06-02. The result is `g2_bpc5_c_lag1_diff` in [chicken/test.csv](03_final/chicken/test.csv).

### Sentiment fields

The [news runner](../Code/News/README.md) verifies both weekly sentiment files. Both series fill missing topic weeks from past observations only.

Files 04 and 08 share the column order below. The original identifiers in the guide and explanation results use `CP_FSI_` for chicken and `HFP_FSI_` for hog futures, followed by the topic code. The loader selects names in the shared topic order. In the final CSVs, the eight inputs are named `g3_<code>_lag1`. Internally the same fields use `hfp_fmsi_<code>` for hog futures and `cp_fmsi_<code>` for chicken, with lowercase codes.

| CSV column | Code | Topic |
| --- | --- | --- |
| `price_quotation` | PC | Price quotation |
| `supply_capacity` | SC | Supply capacity |
| `demand_consumption` | DC | Demand and consumption |
| `cost_profit` | CP | Cost and profit |
| `disease_risk` | DR | Disease risk |
| `policy_regulation` | PR | Policy regulation |
| `industry_expectations` | IE | Industry expectations |
| `emergency_events` | EE | Emergency events |

[datacreate.py](../datacreate.py) uses [data_load.py](../Code/data_load.py) to align by date and apply lags before splitting. Run `python datacreate.py` to check prices, dates, changes, features and missing positions against all six final files. Review copies and four-week samples go to `outputs/data_exports/`.

### Validation records

The family rankings and member matrices in [validation](02_intermediate/validation/) support the Wu comparison. Select the best validation MAPE per family, then combine three members. The six `*_responses.npz` archives supply out-of-sample model responses for Q-learning. The 29-row grids under [Results](../Results/) serve as independent checks after selection. Bits from least to most significant follow PC, SC, DC, CP, DR, PR, IE, EE. Mask 249 excludes SC and DC. Mask 255 retains all eight.

Each archive name combines market and ARIMAX order. Load it with `numpy.load(path, allow_pickle=False)`. The key `level` holds 126 one-step price forecasts at zero-based origins 104–229. A key such as `1.00_64_137` encodes s, context in weeks and topic mask. Its 81 Chronos-2 medians cover 52 prior observations (149–200) and 29 validation observations (201–229). The arrays hold forecasts only. Losses, action values and decisions are recomputed. Run `python Code\Validation.py --rebuild` to write new archives under `outputs/validation/`.

## 3 · Forecast inputs

| Split | Chicken | Hog futures | Zero-based indices | Mondays inclusive |
| --- | --- | --- | --- | --- |
| Train | [201](03_final/chicken/train.csv) | [201](03_final/hog/train.csv) | [0, 201) | 2021-01-11 – 2024-11-11 |
| Validation | [29](03_final/chicken/validation.csv) | [29](03_final/hog/validation.csv) | [201, 230) | 2024-11-18 – 2025-06-02 |
| Test | [58](03_final/chicken/test.csv) | [58](03_final/hog/test.csv) | [230, 288) | 2025-06-09 – 2026-07-13 |

Each file has 15 columns. At week t the target is observed for scoring. The forecast uses only historical target prices. All base lags are already present.

| Columns | Interpretation |
| --- | --- |
| `week` | Monday of the target week |
| `price_cny_per_kg` | Weekly target, CNY/kg. g0 uses the historical prices |
| `g1_epc1_c_lag1` or `g1_epc1_h_lag1` | Economic component at t−1 |
| `g2_bpc*_c_lag1_diff` or `g2_bpc*_h_lag1_diff` | Attention component at t−1 minus t−2. Chicken uses components 1, 2, 3 and 5. Hog futures use 1, 2, 3 and 4. |
| `g3_*_lag1` | Topic score at t−1 in PC, SC, DC, CP, DR, PR, IE, EE order for both markets |

The first training row lacks g1 and g3. The first two lack g2. Blank cells represent unavailable history. See [Features.py](../Code/Features.py) for comparator transformations.
