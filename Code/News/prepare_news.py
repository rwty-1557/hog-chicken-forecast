"""Check the raw news files and optionally run extraction in isolation."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import ROOT, output_root

# ===============================================
# 1. Input contracts of the market scripts
# ===============================================
RAW = ROOT / "Data/01_raw/news"
SCRIPTS = Path(__file__).resolve().parent
SOURCES = {
    "chicken": ("chicken_news.csv", None, "chicken_sentiment.py"),
    "hog": ("hog_news.csv", "hog_articles.xlsx", "hog_sentiment.py"),
}
HEADERS = {
    "chicken": ["title", "published_at", "body"],
    "hog": ["article_id", "section", "title", "publication_date",
            "published_at", "body_length", "body", "url"],
}


# ===============================================
# 2. Preserve the CSV text and original row order
# ===============================================
def stage(market, folder):
    source, expected, script = SOURCES[market]
    path = RAW / source
    dest = folder / expected if expected else path
    folder.mkdir(parents=True, exist_ok=True)
    # Read chicken articles in place with the extractor's decoding policy.
    errors = "strict" if market == "hog" else "replace"
    with path.open(encoding="gb18030", errors=errors, newline="") as handle:
        rows = csv.reader(handle, strict=True)
        header = next(rows)
        if header != HEADERS[market]:
            raise ValueError(f"Unexpected header in {source}: {header}")
        if market == "hog":
            from openpyxl import Workbook
            from openpyxl.cell import WriteOnlyCell
            book = Workbook(write_only=True)
            sheet = book.create_sheet("Sheet1")
            sheet.append(header)
        count = 0
        for count, row in enumerate(rows, 1):
            if len(row) != len(header):
                raise ValueError(f"{source}: unexpected width at record {count}")
            if market == "hog":
                # Treat all article text as literal text, including leading '='.
                cells = []
                for value in row:
                    if len(value) > 32767:
                        raise ValueError(f"Record {count} exceeds the Excel cell limit")
                    cell = WriteOnlyCell(sheet, value=value)
                    cell.data_type = "s"
                    cells.append(cell)
                sheet.append(cells)
    if not count:
        raise ValueError(f"Empty source: {source}")
    if market == "hog":
        book.save(dest)
    elif count != 10062:
        raise ValueError(f"Unexpected chicken record count: {count}")
    print(f"{market}: {count} records -> {dest}", flush=True)
    return SCRIPTS / script


# ===================================================
# 3. Map the original workbook to the frozen hog inputs
# ===================================================
HOG_FIELDS = ("price_quotation", "supply_capacity", "demand_consumption", "cost_profit",
              "disease_risk", "policy_regulation", "industry_expectations", "emergency_events")
HOG_BOOK = "hog_weekly_sentiment.xlsx"


def verify_hog(folder):
    """Compare reindexed weekly news with the forecast inputs."""
    import pandas as pd

    reference = ROOT / "Data/02_intermediate/weekly/08_hog_g3_news_sentiment.csv"
    frame = pd.read_excel(folder / HOG_BOOK, sheet_name="Weekly sentiment")
    dates = pd.to_datetime(frame["week"], errors="raise")
    fields = {field + "_index": field for field in HOG_FIELDS}
    scores = frame[list(fields)].rename(columns=fields)
    weekly = scores.copy()
    weekly.insert(0, "week", dates.dt.strftime("%Y-%m-%d"))
    expected = pd.read_csv(reference, float_precision="round_trip")
    pd.testing.assert_frame_equal(weekly, expected, rtol=0, atol=1e-10)
    dest = folder / reference.name
    weekly.to_csv(dest, encoding="utf-8-sig", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dest, float_precision="round_trip"),
                                  expected, rtol=0, atol=1e-10)
    print(f"Verified {scores.size} hog values over {len(scores)} weeks -> {dest}")


# ===================================================
# 4. Keep extraction separate from the forecast inputs
# ===================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*SOURCES, "all"), default="all")
    parser.add_argument("--run", action="store_true", help="Also execute the market scripts.")
    args = parser.parse_args()
    for market in SOURCES if args.target == "all" else (args.target,):
        folder = output_root() / "news" / market
        script = stage(market, folder)
        if args.run:
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(script)],
                           cwd=folder, check=True)
            if market == "hog":
                verify_hog(folder)
            print(f"Extraction complete -> {folder}")
    print("Forecasting uses the frozen weekly inputs. Extraction does not replace them.")


if __name__ == "__main__":
    main()
