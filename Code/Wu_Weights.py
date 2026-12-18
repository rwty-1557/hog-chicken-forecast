"""Reproduce validation-only member selection and constrained weight optimization."""
from settings import NAMES, RAW, START, output_root, read
from checkpoints import save_json
import numpy as np
import pandas as pd


# =====================================================
# 1. Validation objectives for candidate weight vectors
# =====================================================
def objectives(weights, predictions, y, previous, directions=False):
    # Rows of predictions are weeks. Each weight vector yields one forecast column.
    # The three-member search minimizes mean absolute relative error and error variance.
    f = np.einsum('nk,wk->nw', predictions, weights)
    e = f - y[:, None]
    data = [np.mean(np.abs(e) / y[:, None], axis=0), np.var(e, axis=0)]
    if directions:
        data.append(1 - np.mean(np.sign(f - previous[:, None]) == np.sign(y - previous)[:, None], axis=0))
    return np.column_stack(data)


# ===============================================================
# 2. Pareto filtering and projection onto the probability simplex
# ===============================================================
def pareto(f):
    order = np.lexsort(tuple((f[:, i] for i in reversed(range(f.shape[1])))))
    pending, result = (order, [])
    while len(pending):
        i = pending[0]
        result.append(i)
        pending = pending[1:]
        # Retain candidates that improve at least one objective over the current point.
        pending = pending[(f[pending] < f[i]).any(axis=1)]
    return np.asarray(result)


def project(x):
    # Find the threshold that makes each clipped row nonnegative and sum to one.
    u = np.sort(x, axis=1)[:, ::-1]
    d = (np.cumsum(u, axis=1) - 1) / np.arange(1, u.shape[1] + 1)
    k = (u > d).sum(axis=1) - 1
    return np.maximum(x - d[np.arange(len(x)), k, None], 0)


# =============================================
# 3. Population initialization and search state
# =============================================
def qsearch(p, y, prev, seed):
    """Project adaptation of the three-member weight search."""
    rng = np.random.default_rng(seed)
    n, k, iters = (30, p.shape[1], 30)
    if k == 1:
        w = np.ones((1, 1))
        f = objectives(w, p, y, prev)
        return (w, f, np.array([0]), [])
    # Start with feasible weight vectors and keep the nondominated solutions.
    pop = rng.dirichlet(np.ones(k), size=n)
    f = objectives(pop, p, y, prev)
    pi = pareto(f)
    archive, af = (pop[pi], f[pi])
    ref = np.maximum(f.max(axis=0), 1e-09)
    table = np.zeros((12, 5))
    hist, trace = ([], [])

    # The phase, population diversity and recent improvement index a 12-state table.
    def state(t, population):
        phase = int(t / iters >= 0.3) + int(t / iters >= 0.7)
        diversity = int(population.std(axis=0).mean() < 0.1)
        improve = int(len(hist) > 3 and (hist[-4] - hist[-1]) / 3 > 0.005)
        return 4 * phase + 2 * diversity + improve

    def score(z):
        return np.linalg.norm(z / ref, axis=1)
    chaotic = rng.uniform(0.1, 0.9, size=pop.shape)

    # ==========================================
    # 4. Generate and compare new weight vectors
    # ==========================================
    for t in range(iters):
        s = state(t, pop)
        eps = max(0.05, 0.5 * (1 - np.sqrt(t / iters)))
        eligible = np.flatnonzero(table[s] == table[s].max())
        action = int(rng.integers(5) if rng.random() < eps else rng.choice(eligible))
        best = archive[np.argmin(score(af))]
        if not hist:
            hist.append(float(score(af).min()))
        # Five actions propose moves from peer differences, perturbations,
        # a chaotic sequence or a step toward the current best vector.
        a, b, c = (pop[rng.integers(n, size=n)] for _ in range(3))
        scale = 0.5 * (1 - t / iters)
        partner = pop[rng.permutation(n)]
        if action == 0:
            trial = a + scale * (b - c)
        elif action == 1:
            trial = best + scale * (a - b)
        elif action == 2:
            trial = pop + 0.1 * rng.standard_cauchy(size=pop.shape)
        elif action == 3:
            chaotic = 3.9 * chaotic * (1 - chaotic)
            trial = chaotic
        else:
            trial = (best + pop) * 0.5

        # Generate two more proposals per candidate using paired population members.
        x0, y0 = (pop - 0.5, partner * 0.5 - 0.25)
        chaosx = 3.9 * (np.exp(-np.cos(np.pi * y0)) - 1) * x0
        chaosy = y0 + x0
        cx = best + rng.random(pop.shape) * (chaosx - x0)
        cy = best + rng.random(pop.shape) * (chaosy - y0)
        mask = rng.random(pop.shape) < 0.8
        mask[np.arange(n), rng.integers(k, size=n)] = True
        trial = np.where(mask, trial, pop)

        # Restore feasibility, then update the archive before replacing population members.
        candidate = project(np.vstack([trial, cx, cy]))
        cf = objectives(candidate, p, y, prev)
        pool, pf = (np.vstack([archive, candidate]), np.vstack([af, cf]))
        keep = pareto(pf)
        archive, af = (pool[keep], pf[keep])
        all_p, all_f = (np.stack([pop, *np.split(candidate, 3)]), np.stack([f, *np.split(cf, 3)]))
        ranks = np.stack([score(g) for g in all_f])
        winner = np.argmin(ranks, axis=0)
        pop, f = (all_p[winner, np.arange(n)], all_f[winner, np.arange(n)])
        # Retain the best archived vector and reward both improvement and diversity.
        elite = np.argmin(score(af))
        bad = np.argmax(score(f))
        pop[bad], f[bad] = (archive[elite], af[elite])
        current = float(score(af).min())
        reward = 20 * (hist[-1] - current) + 5 * float(pop.std(axis=0).mean())
        hist.append(current)
        ns = state(t + 1, pop)
        table[s, action] += 0.2 * (reward + 0.9 * table[ns].max() - table[s, action])
        trace.append((s, action, reward, len(archive)))
    # Choose the archived point closest to the origin in the original objective units.
    i = np.argmin(np.linalg.norm(af, axis=1))
    return (archive, af, np.array([i]), trace)


# =======================================================
# 5. Reproduce the validation weights for T6-03 and T6-09
# =======================================================
def select(market):
    folder = RAW / "validation"
    ranking = pd.read_csv(folder / f"{market}_family_ranking.csv", float_precision="round_trip")
    # Keep the best MAPE within each family, then take the first three families.
    ranking = ranking.sort_values(["MAPE", "id"]).drop_duplicates("family")
    members = ranking.id.tolist()[:3]
    frame = pd.read_csv(folder / f"{market}_members.csv", float_precision="round_trip")
    cfg = read(market + "_comparisons.json")["combination"]
    if len(frame) != START - 201 or not frame.date.is_unique or not frame.date.is_monotonic_increasing:
        raise ValueError("Expected 29 validation weeks")
    matrix = frame[members].to_numpy()
    # Reserve the minimum share for every member. Search over the remaining mass
    # and convert the resulting simplex coordinates back to full weights.
    floor = cfg["min_weight"]
    remainder = 1 - len(members) * floor
    adjusted = remainder * matrix + floor * matrix.sum(axis=1, keepdims=True)
    candidates, _, best, _ = qsearch(adjusted, frame.actual.to_numpy(),
                                     frame.previous.to_numpy(), cfg["weight_seed"])
    weights = floor + remainder * candidates[best[0]]
    match = members == cfg["members"] and np.allclose(weights, cfg["weights"], atol=1e-10, rtol=0)
    return dict(members=members, weights=weights.tolist(), matches_final=bool(match))


# The report is written separately. WuCombination.py uses the frozen weights.
if __name__ == "__main__":
    result = {market: select(market) for market in NAMES}
    save_json(output_root() / "selection" / "wu_weights.json", result)
    for key, choice in result.items():
        print(key, choice)
