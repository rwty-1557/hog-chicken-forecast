"""Paths are relative to the project directory, including when launched from an IDE."""
import os
import json
from pathlib import Path

# =======================================
# 1. Project paths and market identifiers
# =======================================
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
INTERMEDIATE = DATA / "02_intermediate"
FINAL = DATA / "03_final"
SPLITS = {"train": (0, 201), "validation": (201, 230), "test": (230, 288)}
RESULTS = ROOT / "Results"
CONFIG = ROOT / "Code" / "config"
NAMES = ("chicken", "hog")


# Set FORECAST_OUTPUT_DIR to a relative path such as outputs/run_2
# to keep results from different experiments in separate directories.
def output_root():
    """Resolve an output directory under the package outputs tree."""
    base = (ROOT / "outputs").resolve()
    if not base.is_relative_to(ROOT):
        raise ValueError("The outputs directory must be inside the package")
    configured = Path(os.getenv("FORECAST_OUTPUT_DIR", "outputs"))
    resolved = (ROOT / configured).resolve()
    if configured.is_absolute() or not resolved.is_relative_to(base):
        raise ValueError("FORECAST_OUTPUT_DIR must be relative and under outputs/")
    return resolved

# ==========================================
# 2. CPU thread limits and offline inference
# ==========================================
# Apply these variables before importing numerical and model libraries.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TORCHDYNAMO_DISABLE",
            "HF_HUB_DISABLE_PROGRESS_BARS"):
    os.environ[key] = "1"


# ===========================================
# 3. Frozen configuration and test boundaries
# ===========================================
def read(name):
    return json.loads((CONFIG / name).read_text(encoding="utf-8-sig"))


def data_dir(target):
    return FINAL / target

# The test interval is [START, END). Week START - 1 supplies its first lag.
RUNTIME = read("runtime.json")
START = RUNTIME["test_start"]
END = RUNTIME["test_end_exclusive"]


# ==========================================
# 4. Error measures and directional accuracy
# ==========================================
def score(y, pred, prev):
    import numpy as np
    y, pred, prev = map(np.asarray, (y, pred, prev))
    if not len(y) or y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError("Forecasts must be nonempty, finite and match the number of observations.")
    # RMSE and MAE retain the price unit. MAPE and DA are percentages.
    e = pred - y
    return {
        "RMSE": float(np.sqrt(np.mean(e ** 2))), "MAE": float(np.mean(np.abs(e))),
        "MAPE": float(100*np.mean(np.abs(e/y))),
        # A zero forecast change matches only a zero observed change.
        "DA": float(100*np.mean(np.sign(pred-prev)==np.sign(y-prev))),
    }


def interval_score(data, pred, start, end):
    # Align each forecast with its own previous observed price.
    return score(data["y"][start:end], pred, data["y"][start-1:end-1])
