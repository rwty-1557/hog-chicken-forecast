"""Prepare a package-local Python environment and verify the runtime."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import os
import struct
import subprocess
import sys
import venv

# ==============================================
# 1. Environment location and CPU package source
# ==============================================
ROOT = Path(__file__).resolve().parents[1]
ENV_DIR = ROOT / ".venv"
REQUIRED_PYTHON = (3, 13)
WEIGHTS = ROOT / "Data/chronos2/model.safetensors"
WEIGHTS_SHA256 = "492290ae82bb89f9769e3479ce90b3179de1f33e600c34daa0352531538b23cd"
REQUIREMENTS = ROOT / "requirements.txt"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
PYTHON_DOWNLOAD = "https://www.python.org/downloads/release/python-3133/"


# ======================================================
# 2. Interpreter checks and virtual environment creation
# ======================================================
def main():
    """Install pinned packages in .venv, optionally using a local wheel directory."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, help="Install offline from this directory of wheels.")
    args = parser.parse_args()
    if sys.version_info[:2] != REQUIRED_PYTHON or struct.calcsize("P") != 8:
        parser.error(f"Install 64-bit Python 3.13 (reference: 3.13.3): {PYTHON_DOWNLOAD}")
    # Use one lock file for the CPU wheel and the complete environment.
    pins = [line.strip() for line in REQUIREMENTS.read_text(encoding="utf-8-sig").splitlines()
            if line.strip().startswith("torch==")]
    if len(pins) != 1 or not pins[0].endswith("+cpu"):
        parser.error("Expected exactly one torch==VERSION+cpu entry in requirements.txt.")
    if args.wheelhouse and not args.wheelhouse.is_dir():
        parser.error("The wheelhouse directory does not exist.")

    # Check local weights before creating
    # an environment or fetching dependencies for the two-market smoke test.
    if not WEIGHTS.is_file():
        parser.error(
            "Missing Data/chronos2/model.safetensors. Restore the weights from the full package. "
            "See README.md."
        )
    with WEIGHTS.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHTS_SHA256:
            parser.error("Unexpected Chronos-2 weights. Restore Data/chronos2/model.safetensors from the full package.")

    if ENV_DIR.is_symlink() or not ENV_DIR.resolve().is_relative_to(ROOT):
        parser.error(".venv must be inside the package.")
    # Use this environment's interpreter for every installation and verification step.
    python = ENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(ENV_DIR)
    # A pre-existing environment can point to a different Python installation.
    version_check = subprocess.run(
        [str(python), "-c",
         "import struct,sys; sys.exit(sys.version_info[:2] != (3,13) or struct.calcsize('P') != 8)"],
    )
    if version_check.returncode:
        parser.error("The package .venv uses a different Python. Rename it and rerun setup.")

    # =============================================
    # 3. Online and offline dependency installation
    # =============================================
    pip = [str(python), "-m", "pip", "--disable-pip-version-check", "--no-cache-dir"]
    if args.wheelhouse:
        # Both pip commands must use the local wheel directory in offline mode.
        wheels = ["--no-index", "--find-links", str(args.wheelhouse.resolve())]
        torch_source = wheels
    else:
        wheels = []
        torch_source = ["--index-url", TORCH_INDEX]
    print("Installing CPU PyTorch...", flush=True)
    try:
        # Install the CPU build first. The second pass resolves its pinned dependencies.
        subprocess.run([*pip, "install", "--no-deps", *torch_source, pins[0]], check=True)
        print("Installing locked dependencies...", flush=True)
        subprocess.run([*pip, "install", *wheels, "-r", str(REQUIREMENTS)], cwd=ROOT, check=True)
        subprocess.run([*pip, "check"], check=True)
    except subprocess.CalledProcessError as exc:
        hint = (
            "Check that the wheelhouse contains compatible Windows x86-64 Python 3.13 wheels."
            if args.wheelhouse else
            "If the package indexes are unavailable, use --wheelhouse. See README.md."
        )
        raise SystemExit(f"Dependency setup failed (exit {exc.returncode}). {hint}") from exc

    # ================================================
    # 4. Reference checks and two-week model inference
    # ================================================
    def run_script(name, *arguments):
        subprocess.run([str(python), "-B", "-X", "utf8", str(ROOT / "Code" / name), *arguments],
                       cwd=ROOT, check=True)

    # First verify the weekly inputs. Evaluate.py reads Results/weekly.csv.
    # The smoke run then starts from
    # the market inputs and checks four new predictions against those records.
    print("Verifying the six model input files...", flush=True)
    run_script("../datacreate.py")
    print("Recomputing reference metrics and DM tests from the supplied forecasts...", flush=True)
    run_script("Evaluate.py")
    print("Testing two forecast weeks per market. Fitting the historical base may take a few minutes.",
          flush=True)
    run_script("Final_Predict.py", "--target", "all", "--smoke")
    run_script("Evaluate.py", "--smoke")
    print(f"Ready: {python}")


if __name__ == "__main__":
    main()
