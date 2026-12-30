# Article-to-week reconstruction

Run `python Code\News\prepare_news.py --run`. Files go to outputs/news. Original articles and lexicons are read-only. Each Monday identifies the week through Sunday. Convert a 1–5 mean to a 0–100 index using 25 × (mean − 1). For missing topics average observed means in the previous two weeks, extend to four weeks if needed and use neutral 3 if still empty. Forecast inputs lag these indices one week.

## Chicken

[chicken_sentiment.py](chicken_sentiment.py) scores 10,062 articles. Observed indices are recorded to six decimals before restoring the rating scale to fill 30 missing topic-weeks. Final indices are rounded to six decimals and checked against [file 04](../../Data/02_intermediate/weekly/04_chicken_g3_news_sentiment.csv).

## Hog futures

[hog_sentiment.py](hog_sentiment.py) reads the workbook staged by [prepare_news.py](prepare_news.py). The 23,009 records yield 22,271 in-period articles. Reset labels after filtering so publication dates and scores use the same positions. The workbook records observed means, completed means, sources and indices. The composite is auxiliary. The runner checks the eight indices against [file 08](../../Data/02_intermediate/weekly/08_hog_g3_news_sentiment.csv) to within 1e-10 to allow Excel serialization.
