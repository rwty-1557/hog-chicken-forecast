"""Verify the supplied weekly results or evaluate freshly computed paper rows."""
import argparse
import hashlib
from pathlib import Path
from settings import ROOT, NAMES, RESULTS, START, END, RUNTIME, data_dir, score, output_root
from data_load import load
from Models import MODELS
from Execution import PROPOSED
import numpy as np
import pandas as pd
from scipy.stats import norm, t


# =================================================
# 1. Reference precision and paired loss statistics
# =================================================
def read_csv(path):
    # Preserve the stored floating-point values when reading weekly predictions.
    return pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")


def paired(diff, lag):
    """One-step DM, Bartlett weights, finite-sample correction and two-sided t test."""
    n = len(diff)
    centered = diff - diff.mean()
    variance = centered @ centered / n
    # Lag 0 uses only the contemporaneous variance. Lag 4 adds four
    # Bartlett-weighted autocovariances of the weekly loss differential.
    for j in range(1, lag + 1):
        variance += 2 * (1 - j / (lag + 1)) * (centered[j:] @ centered[:-j]) / n
    se = np.sqrt(variance / (n - 1))
    if se <= 0 or not np.isfinite(se):
        raise ValueError("Degenerate paired losses")
    # Use a two-sided t test. The approximate 80% minimum detectable effect
    # is expressed in the units of the loss differential.
    statistic = diff.mean() / se
    return dict(mean_gain=diff.mean(), se=se, dm=statistic,
                p=2 * t.sf(abs(statistic), n - 1),
                mde80=(norm.ppf(.975) + norm.ppf(.8)) * se)


# ==================================================
# 2. Score each seed and construct one loss per week
# ==================================================
def evaluate(frame, data):
    y = data["y"][START:END]
    prev = data["y"][START-1:END-1]
    scores, errors = [], []
    # Confirm that dates, observed prices and previous prices align before scoring.
    for seed, rows in frame.groupby("seed"):
        rows = rows.sort_values("date")
        np.testing.assert_array_equal(rows.date, data["week"][START:END])
        np.testing.assert_allclose(rows.actual, y, rtol=0, atol=1e-9)
        np.testing.assert_allclose(rows.previous, prev, rtol=0, atol=1e-9)
        values = rows.forecast.to_numpy()
        scores.append(score(y, values, prev))
        errors.append(np.abs(values - y))
    # Average losses across seeds within a week before pairing models.
    err = np.array(errors)
    losses = dict(APE=(100 * err / y).mean(axis=0), AE=err.mean(axis=0),
                  SE=(err ** 2).mean(axis=0))
    return pd.DataFrame(scores).mean().to_dict(), losses


# ================================================
# 3. File integrity and two-week prediction checks
# ================================================
def verify_files(manifest):
    """Check the distributed files, leaving local outputs and operating-system files alone."""
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing or invalid file: {name}")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    print("All listed file hashes match.")


# Match each smoke path against its own seed and date.
def verify_smoke(weekly, selected=None):
    """Check proposed rows by default or an explicit list of two-week runs."""
    for key in dict.fromkeys(selected or PROPOSED.values()):
        market = MODELS[key][0]
        path = output_root() / "smoke" / (key + ".csv")
        if not path.is_file():
            raise SystemExit(f"Missing {key}. Run python Code/Compare.py --row {key} --smoke first.")
        sample = read_csv(path).sort_values(["seed", "date"])
        ref = weekly[weekly.row_id == key].sort_values(["seed", "date"]).groupby("seed").head(2)
        for column in ("row_id", "seed", "date"):
            np.testing.assert_array_equal(sample[column], ref[column], err_msg=key)
        largest = float(np.max(np.abs(sample.forecast.to_numpy() - ref.forecast.to_numpy())))
        for column in ("actual", "previous", "forecast"):
            atol = 1e-4 if column == "forecast" else 1e-9
            np.testing.assert_allclose(sample[column], ref[column], atol=atol, rtol=0,
                                       equal_nan=False, err_msg=f"{key} {column}")
        print(f"{key} {market}: {len(sample)} values verified, max forecast difference {largest:.3g}")


# =====================================
# 4. Choose the source of the forecasts
# =====================================
# Run python Code/Evaluate.py --xlsx for the reference tables.
# Use --computed for full-length forecasts generated in this output directory.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Check the two-week proposed forecasts.")
    mode.add_argument("--computed", action="store_true", help="Read full-length rows in outputs/forecasts.")
    parser.add_argument("--row", nargs="+", type=str.upper, metavar="ID",
                        help="With --smoke, verify only the specified model rows.")
    parser.add_argument("--hashes", type=Path, metavar="FILE", help="Check files against an external SHA-256 manifest.")
    parser.add_argument("--xlsx", action="store_true", help="Export all verified Tables 3-6 to Excel.")
    args = parser.parse_args()
    if args.row and (not args.smoke or set(args.row) - MODELS.keys()):
        parser.error("--row requires --smoke and valid paper IDs. Use Compare.py --list.")
    if args.xlsx and args.smoke:
        parser.error("Tables require full-length forecasts.")
    if args.hashes:
        if not args.hashes.is_file():
            parser.error("Specify a valid manifest file with --hashes FILE.")
        verify_files(args.hashes)
    forecasts = output_root() / "forecasts"
    # A smoke run leaves no full-length row files. Skip an empty computed check
    # without creating a report that could be mistaken for a successful comparison.
    if args.computed and not any((forecasts / f"{key}.csv").is_file() for key in MODELS):
        if args.xlsx:
            raise SystemExit("No completed forecasts. Use --xlsx alone to export supplied results.")
        print("Skipped computed checks. No full-length forecasts were found.")
        print("Run python Code/Final_Predict.py --target all or python Code/Compare.py --row T3-01 first.")
        print("Two-week runs are separate. Use --smoke to verify both proposed models.")
        return
    metrics = read_csv(RESULTS / "metrics.csv").set_index("row_id", verify_integrity=True)
    expected = read_csv(RESULTS / "dm.csv").set_index("row_id", verify_integrity=True)
    weekly = read_csv(RESULTS / "weekly.csv")
    if set(metrics.index) != set(MODELS) or set(weekly.row_id) != set(MODELS):
        raise ValueError("Catalog and reference IDs differ")
    if set(expected.index) != set(MODELS) - set(PROPOSED.values()):
        raise ValueError("Unexpected DM comparison IDs")
    if args.smoke:
        verify_smoke(weekly, args.row)
        return
    if set(metrics.index[metrics.ir_pct.isna()]) != set(PROPOSED.values()):
        raise ValueError("Only the proposed rows should have blank IR values.")
    out = output_root() / ("computed_checks" if args.computed else "reference_checks")
    out.mkdir(exist_ok=True, parents=True)
    summaries, pairs, losses = {}, [], {}

    # =================================================================
    # 5. Verify full-length paths and compare models within each market
    # =================================================================
    for market in NAMES:
        data = load(data_dir(market), market, RUNTIME)
        for key, (name, model) in MODELS.items():
            if market != name:
                continue
            # Align by seed and date so row order in a CSV does not affect the comparison.
            reference = weekly[weekly.row_id == key].sort_values(["seed", "date"])
            path = forecasts / (key + ".csv")
            if args.computed and not path.is_file():
                continue
            frame = read_csv(path).sort_values(["seed", "date"]) if args.computed else reference
            if set(frame.row_id) != {key} or frame.seed.nunique() != metrics.loc[key, "seeds"]:
                raise ValueError(f"{key}: wrong row ID or seed count")
            np.testing.assert_array_equal(frame.seed, reference.seed)
            results, losses[key] = evaluate(frame, data)
            difference = np.max(np.abs(frame.forecast.to_numpy() - reference.forecast.to_numpy()))
            delta = max(abs(value - metrics.loc[key, k.lower()]) for k, value in results.items())
            tolerance = 1e-4 if args.computed else 1e-9
            summaries[key] = dict(row_id=key, **results, ir_pct=None, max_forecast_diff=difference,
                                  max_metric_diff=delta, match=max(delta, difference) <= tolerance)

        # A comparator can be scored alone. Pairing requires its own market's proposed row.
        own = PROPOSED[market]
        if own not in losses:
            continue
        for key, values in losses.items():
            if key == own or MODELS[key][0] != market:
                continue
            for loss, series in values.items():
                # Positive loss differences favor the proposed model. The percentage gain
                # uses the comparator's mean loss as the denominator.
                diff = series - losses[own][loss]
                for lag in (0, 4):
                    result = paired(diff, lag)
                    gain = 100 * diff.mean() / series.mean()
                    pairs.append(dict(market=market, row_id=key, loss=loss, lag=lag,
                                      gain_pct=gain, **result))
                    # Only the APE series supplies the paper's IR. Its mean is independent of lag.
                    if loss == "APE" and lag == 0:
                        summary = summaries[key]
                        summary["ir_pct"] = gain
                        ir_delta = abs(gain - metrics.loc[key, "ir_pct"])
                        summary["max_metric_diff"] = max(summary["max_metric_diff"], ir_delta)
                        summary["match"] = summary["match"] and ir_delta <= tolerance
                    if loss == "APE" and not args.computed:
                        ref = expected.loc[key]
                        np.testing.assert_allclose([gain, result["p"]],
                                                   [ref.mape_gain_pct, ref.p_hac4 if lag else ref.p_dm],
                                                   rtol=0, atol=1e-9, err_msg=key)

    # ==============================================
    # 6. Save diagnostics and export complete tables
    # ==============================================
    # Write discrepancy details before reporting failed rows to the caller.
    pd.DataFrame(summaries.values()).to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pairs, columns=["market", "row_id", "loss", "lag", "gain_pct", "mean_gain",
                                  "se", "dm", "p", "mde80"]).to_csv(
        out / "dm.csv", index=False, encoding="utf-8-sig")
    failed = [row["row_id"] for row in summaries.values() if not row["match"]]
    print(f"{len(summaries)} rows, {len(pairs)//6} paired comparisons -> {out}")
    if failed:
        raise SystemExit(f"Different from the paper: {failed}")
    print("All evaluated predictions and metrics match the reference tolerance.")
    # The workbook needs all unique IDs, including the two shared ARIMA rows.
    if args.xlsx:
        if set(summaries) != set(MODELS):
            raise SystemExit("Workbook export needs all 102 rows. For supplied results use --xlsx alone.")
        from export_tables import export
        export(metrics, summaries, out / "tables_3_6.xlsx")
    if args.computed and any(key not in PROPOSED.values() and row["ir_pct"] is None
                             for key, row in summaries.items()):
        print("IR and DM need a completed proposed forecast for the same market.")


if __name__ == "__main__":
    main()
