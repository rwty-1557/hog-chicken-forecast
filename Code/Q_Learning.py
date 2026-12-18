"""Search the validation grid and compare the selected parameters with the frozen model."""
import argparse
from settings import NAMES, RAW, output_root, read
import numpy as np
import pandas as pd
from checkpoints import save_json

# ===================================================
# 1. Candidate coordinates and fixed model parameters
# ===================================================
# The column order defines the action indices below and the tie-breaking order.
KEYS = ['window', 'level_share', 'base_weight', 'inertia_weight', 'chronos_context', 'chronos_weight']


def parameters(row, cfg):
    out = {'order': cfg['fixed']['arimax_order'], 'change_scale': cfg['fixed']['change_scale']}
    for key in KEYS:
        out[key] = int(row[key]) if key in ['window', 'chronos_context'] else float(row[key])
    return out


# ===========================================
# 2. One seeded search over validation losses
# ===========================================
def search(f, seed, cfg):
    rng = np.random.default_rng(seed)
    # Each row in C is a parameter vector. A query looks up its precomputed RMSE.
    C = f[KEYS].to_numpy(float)
    loss = f.RMSE.to_numpy(float)
    budget = cfg['max_queries_per_run']
    n = len(f)
    q = np.zeros((27, 9))
    seen = set()
    trace = []
    best = int(rng.integers(n))
    scale = float(loss[best])
    stall = 0

    # Three bins each for budget use, stalled queries and level share give 27 states.
    def state():
        return (min(2, int(3 * len(seen) / budget)) * 3 + min(2, stall // 3)) * 3 + int(np.searchsorted([0, 0.5, 1], C[best, 1]))

    # Track the best candidate so far and normalize its gain by the initial loss.
    def query(i, action):
        nonlocal best, stall
        old = loss[best]
        seen.add(int(i))
        if (loss[i], tuple(C[i])) < (loss[best], tuple(C[best])):
            best = int(i)
            stall = 0
        else:
            stall += 1
        trace.append(dict(query=len(seen), candidate=int(i), action=action, best_validation_RMSE=float(loss[best])))
        return float((old - loss[best]) / max(scale, 1e-12))

    # The initial random candidate counts toward the query budget.
    query(best, -1)

    # =====================================
    # 3. Local moves and global exploration
    # =====================================
    while len(seen) < min(budget, n):
        options = {}
        # Actions 0-5 change one coordinate while holding the other five fixed.
        for j in range(6):
            mask = np.ones(n, dtype=bool)
            for k in range(6):
                if k != j:
                    mask &= C[:, k] == C[best, k]
            ids = [i for i in np.flatnonzero(mask) if i not in seen]
            if ids:
                options[j] = np.array(ids, dtype=int)
        # Actions 6 and 7 vary the correction weight together with level share
        # or base weight. Action 8 below can reach any unseen candidate.
        for action, dims in [(6, (1, 5)), (7, (2, 5))]:
            mask = np.ones(n, dtype=bool)
            for k in range(6):
                if k not in dims:
                    mask &= C[:, k] == C[best, k]
            ids = [i for i in np.flatnonzero(mask) if i not in seen]
            if ids:
                options[action] = np.array(ids, dtype=int)
        options[8] = np.array(sorted(set(range(n)) - seen))
        actions = sorted(options)
        s = state()

        # Explore less often as the budget runs down. Resolve tied Q values by seed.
        epsilon = max(cfg['epsilon_min'], cfg['epsilon_initial'] * (1 - len(seen) / budget))
        if rng.random() < epsilon:
            action = int(rng.choice(actions))
        else:
            highest = max(q[s, b] for b in actions)
            action = int(rng.choice([a for a in actions if np.isclose(q[s, a], highest)]))
        ids = options[action].copy()
        rng.shuffle(ids)
        # Query at most four global or eight local candidates without exceeding the budget.
        ids = ids[:min(4 if action == 8 else 8, budget - len(seen))]
        # Subtract the cost of every queried candidate before the temporal-difference update.
        reward = sum((query(int(i), action) for i in ids)) - cfg['query_cost'] * len(ids)
        q[s, action] += cfg['learning_rate'] * (reward + cfg['discount_factor'] * q[state()].max() - q[s, action])
    return (best, trace, q)


# ===============================================================
# 4. Run independent seeds and compare with the frozen parameters
# ===============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuilt", action="store_true", help="Read outputs/validation instead.")
    args = parser.parse_args()
    cfg = read("q_search.json")
    out = output_root() / "selection"
    # Use supplied validation scores by default. The --rebuilt flag reads fresh scores.
    source = (output_root() if args.rebuilt else RAW) / "validation"
    selected, runs = {}, []
    for market in NAMES:
        grid = pd.read_csv(source / cfg["ranking_files"][market], float_precision="round_trip")
        # Sorting by coordinates stabilizes candidate indices across ranking files.
        grid = grid.sort_values(KEYS, kind="stable").reset_index(drop=True)
        if grid.empty or not np.isfinite(grid[KEYS + ["RMSE"]]).all().all():
            raise ValueError(f"Invalid {market} validation scores")
        choices = []
        for seed in cfg["seeds"]:
            index, trace, q = search(grid, seed, cfg)
            row = grid.iloc[index]
            choices.append((row.RMSE, tuple(row[KEYS]), index))
            runs.append(dict(market=market, seed=seed, queries=len(trace),
                             validation_RMSE=row.RMSE, **parameters(row, cfg)))
            save_json(out / market / f"{seed}.json", dict(trace=trace, q=q.tolist()))

        # Choose by validation RMSE, then by the parameter tuple. Report the result
        # without changing the JSON files used for test forecasts.
        rmse, _, best = min(choices)
        params = parameters(grid.iloc[best], cfg)
        match = params == read(market + "_final.json")
        selected[market] = dict(parameters=params, validation_RMSE=rmse, matches_final=match)
        print(market, f"validation RMSE={rmse:.8f}, matches final={match}")
    pd.DataFrame(runs).to_csv(out / "runs.csv", index=False, encoding="utf-8-sig")
    save_json(out / "selected.json", selected)
    print(out)


if __name__ == "__main__":
    main()
