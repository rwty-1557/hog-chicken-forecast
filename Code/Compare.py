"""Compute the selected paper rows from their weekly inputs."""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from settings import NAMES, output_root
from Execution import execute, PROPOSED
from Final_Predict import run as proposed
from Models import MODELS, PARAMETERS, comparator
from checkpoints import save_csv


# =======================================================
# 1. Dispatch one paper ID to the appropriate entry point
# =======================================================
def compute(key, smoke):
    market, name = MODELS[key]
    # Both entry points use Final_Predict.run for the proposed rows.
    if key == PROPOSED[market]:
        return proposed(market, smoke)
    return execute(key, market, lambda data, end, cache: comparator(key, data, end, cache), smoke)


# ========================================================
# 2. Select unique configurations for the requested tables
# ========================================================
def select(args):
    for key, (market, name) in sorted(MODELS.items(), key=lambda item: item[1][0]):
        if args.target not in ("all", market):
            continue
        if args.row and key not in args.row:
            continue
        # Table 3 reuses T5-01 and T4-01. Each ID is yielded only once,
        # even when its univariate and grouped tables are selected together.
        tables = {{"4": 5, "5": 4}.get(key[1], int(key[1]))}
        if key in ("T4-01", "T5-01"):
            tables.add(3)
        if args.table and tables.isdisjoint(args.table):
            continue
        yield key


# =================================================
# 3. Command-line options and interactive selection
# =================================================
# Run these examples from the project root.
#   python Code/Compare.py --table 3 --target chicken --list
#   python Code/Compare.py --row T5-07 T4-25 --smoke --jobs 2
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*NAMES, "all"), default="all")
    parser.add_argument("--table", nargs="+", type=int, choices=(3, 4, 5, 6))
    parser.add_argument("--row", nargs="+", type=str.upper, metavar="ID")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="First two weeks for each selected row.")
    args = parser.parse_args()
    if len(sys.argv) == 1 and sys.stdin.isatty():
        selection = input("1. Chicken (51)  2. Hog (51)  3. Both (102)  4. Row IDs: ").strip()
        if selection == "4":
            args.row = input("IDs separated by spaces, e.g. T5-01 T4-01: ").upper().split()
            if not args.row:
                parser.error("Please specify an ID.")
        elif selection in ("1", "2", "3"):
            args.target = {"1": "chicken", "2": "hog", "3": "all"}[selection]
        else:
            parser.error("Choose 1, 2, 3 or 4.")
    unknown = set(args.row or []) - MODELS.keys()
    if unknown:
        parser.error(f"Unknown IDs {sorted(unknown)}. Use --list for the catalog.")
    keys = list(select(args))
    if not keys or args.jobs < 1:
        parser.error("Select at least one row and a positive number of workers.")

    # Preview the selection without loading the weekly data or fitting a model.
    if args.list:
        for key in keys:
            market, name = MODELS[key]
            spec = PARAMETERS[market]["grouped"].get(key)
            inputs = f" g0-g{spec['group']}" if spec and spec["group"] else (
                " g0" if key[1] != "6" else "")
            print(key, market, name + inputs)
        print(f"{len(keys)} rows")
        return

    # ================================
    # 4. Serial and parallel execution
    # ================================
    results = {}

    def finish(key, row):
        results[key] = row
        print(f"{len(results)}/{len(keys)}  {key}  complete", flush=True)

    if args.jobs == 1:
        for key in keys:
            finish(key, compute(key, args.smoke))
    else:
        # Each worker owns a whole paper row, including its seed-specific fits.
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(keys))) as pool:
            futures = {pool.submit(compute, key, args.smoke): key for key in keys}
            for task in as_completed(futures):
                finish(futures[task], task.result())

    # Write the summary in catalog order even when workers finish out of order.
    path = output_root() / ("smoke" if args.smoke else "forecasts") / "last_batch.csv"
    save_csv(path, list(results[keys[0]]), [results[k] for k in keys])
    print(f"Completed {len(keys)} rows. Summary -> {path}")


if __name__ == "__main__":
    main()
