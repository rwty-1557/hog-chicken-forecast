"""Shared rolling evaluation and restartable output for a single paper row."""
import hashlib
import sys
from functools import lru_cache
from importlib.metadata import version

from settings import ROOT, DATA, RUNTIME, START, END, data_dir, output_root, interval_score
from checkpoints import Checkpoints, save_csv, task_lock
from data_load import load
import numpy as np

# =====================================
# 1. Paper IDs and weekly output fields
# =====================================
PROPOSED = {"hog": "T6-06", "chicken": "T6-12"}
FIELDS = ("row_id", "seed", "date", "actual", "forecast", "previous")
COMPONENTS = ("previous", "base_change", "base", "residual", "beta", "no_news", "bound", "news", "correction", "forecast")


# ========================================
# 2. Checkpoint signature for this process
# ========================================
# Cache the digest once per worker. Changes to the source files, apart from
# the independent news extraction scripts, give the next process a different checkpoint directory.
@lru_cache
def signature():
    """Avoid reusing a checkpoint after changes to inputs, code, settings or libraries."""
    h = hashlib.sha256(sys.version.encode())
    for name in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn",
                 "torch", "chronos-forecasting", "transformers"):
        h.update(version(name).encode())
    for folder in (ROOT / "Code", DATA / "03_final", DATA / "chronos2"):
        for path in sorted(folder.rglob("*")):
            if "News" not in path.relative_to(ROOT).parts and path.suffix in (".py", ".json", ".csv", ".xlsx", ".safetensors"):
                h.update(path.relative_to(ROOT).as_posix().encode())
                with path.open("rb") as f:
                    h.update(hashlib.file_digest(f, "sha256").digest())
    return h.hexdigest()[:16]


# ================================================
# 3. Run a single configuration under its row lock
# ================================================
def execute(key, market, predict, smoke=False):
    # Smoke runs have their own output tree and use the first two test weeks.
    end = START + 2 if smoke else END
    out = output_root() / ("smoke" if smoke else "forecasts")
    data = load(data_dir(market), market, RUNTIME)
    token = signature()
    folder = out / "cache" / key / token
    # Each row can run in parallel with other IDs while its own files stay protected.
    with task_lock(out / "cache" / key):
        print(f"{key} {market} | {end - START} weeks | starting", flush=True)
        cache = Checkpoints(folder, key + "_" + token, 10)
        values, parts = predict(data, end, cache)

        # ===========================================
        # 4. Weekly records and seed-averaged metrics
        # ===========================================
        rows, scores = [], []
        # Score each seed separately before averaging the four metrics.
        # Keep the individual weekly paths for the paired loss tests in Evaluate.py.
        for seed, path in values.items():
            scores.append(interval_score(data, path, START, end))
            for t, price in enumerate(path, START):
                rows.append(dict(row_id=key, seed=seed, date=data["week"][t],
                                 actual=data["y"][t], forecast=price, previous=data["y"][t-1]))
        result = dict(row_id=key, market=market, seeds=len(values), weeks=end - START)
        result.update({k: float(np.mean([s[k] for s in scores])) for k in scores[0]})

        # Only proposed rows supply the full decomposition. The base and correction
        # fields include their fitted weights. The residual field is unweighted.
        if parts is not None:
            details = [dict(date=data["week"][i+START], actual=data["y"][i+START],
                            **{field: parts[field][i] for field in COMPONENTS})
                       for i in range(end-START)]
            save_csv(out / f"{market}_components.csv", list(details[0]), details)
        save_csv(out / f"{key}.csv", FIELDS, rows)
        save_csv(out / "metrics" / f"{key}.csv", list(result), [result])
        print(f"{key} | RMSE {result['RMSE']:.6f} | MAE {result['MAE']:.6f} | "
              f"MAPE {result['MAPE']:.6f}% | DA {result['DA']:.4f}% -> {out / (key+'.csv')}",
              flush=True)
        return result

# ============================
# 5. Standalone model commands
# ============================
def run_single(rows, forecast):
    """Pass only a supported row to the implementation in the current file."""
    import argparse
    from Models import MODELS, PARAMETERS

    parser = argparse.ArgumentParser(description="Run one model with its frozen paper settings.")
    parser.add_argument("--row", type=str.upper, choices=rows, required=True)
    parser.add_argument("--smoke", action="store_true", help="Only the first two test weeks.")
    args = parser.parse_args()
    market, _ = MODELS[args.row]

    def predict(data, end, cache):
        from Models import comparator
        return comparator(args.row, data, end, cache)

    return execute(args.row, market, predict, args.smoke)
