"""Generate training and validation forecasts only. One file per order and set of inputs."""
from settings import RUNTIME, DATA, data_dir
from Predict import ARIMAX, Chronos2
import pandas as pd
import numpy as np
from collections import defaultdict
import math
from Q_Learning import CONFIG as cfg


# ====================================================
# 1. Construct one-step inputs and warm-up predictions
# ====================================================
def inputs(market):
    """Read weeks 0–229 only, preserving the dates and the published feature order."""
    table = pd.concat([pd.read_csv(data_dir(market)/(part+'.csv'),float_precision='round_trip')
                       for part in ('train','validation')],ignore_index=True)
    if len(table) != 230:
        raise ValueError('Expected 201 training and 29 validation weeks')
    data = {key: table.filter(regex='^g%d_' % i).to_numpy() for i, key in enumerate('EAS', 1)}
    data['week'] = table.week.to_numpy()
    data['y'] = table.price_cny_per_kg.to_numpy()
    return data


def levels(data, order):
    """Expand the ARIMAX fit by one observation at each forecast origin."""
    return np.array([ARIMAX.arimax_point(data, t, order, 0, True, RUNTIME)['value'] for t in range(104, 230)])


def benchmark(y, level, s):
    """Retain fraction s of the predicted change from the last observed price."""
    return np.r_[np.full(104, np.nan), y[103:229] + s * (level - y[103:229])]


def residual(data, errors, c, k):
    """Forecast past benchmark errors at 52 initialization and 29 validation origins."""
    cov = np.column_stack((data['A'], data['S'][:, [i for i in range(8) if k >> i & 1]]))
    values = []
    for first, last in [(149, 201), (201, 230)]:
        for t in range(first, last, 16):
            values.extend(Chronos2.predict_block(DATA / 'chronos2', errors, cov, 104, c, t, min(t + 16, last), RUNTIME))
    return np.asarray(values)


# Stage 1: four decisions, with a distinct state for each ordered prefix.
def learn(domains, n, seed, lookup):
    """Learn retained change and context jointly with two provisional decisions."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(4).tolist()
    choices = [domains[i] for i in order]
    # The state is the ordered prefix. Do not revisit evaluated leaves.
    count = defaultdict(int)
    Q = {}
    seen = defaultdict(set)
    history = []
    visited = set()

    def update(path, gain):
        target = gain
        for j in range(3, -1, -1):
            prefix = path[:j]
            a = path[j]
            key = (prefix, a)
            seen[prefix].add(a)
            q = Q.get(key, 0.0)
            Q[key] = q + cfg['rate'] * (target - q)
            target = cfg['discount'] * max((Q[prefix, b] for b in seen[prefix]))

    def restore(path):
        return tuple(path[order.index(j)] for j in range(4))
    for ep in range(n):
        eps = cfg['epsilon_initial'] + (cfg['epsilon_end'] - cfg['epsilon_initial']) * ep / n
        p = ()
        for j, domain in enumerate(choices):
            capacity = math.prod(map(len, choices[j + 1:]))
            options = [x for x in domain if count[p + (x,)] < capacity]
            fresh = [x for x in options if x not in seen[p]]
            if fresh:
                a = fresh[rng.integers(len(fresh))]
            elif rng.random()<eps:a=options[rng.integers(len(options))]
            else:a=max(options,key=lambda x:Q[p,x])
            p = p + (a,)
            count[p] += 1
        k = restore(p)
        assert k not in visited
        visited.add(k)
        loss = lookup(k)
        if not ep:
            base = loss
        history.append((p, base - loss))
        update(*history[-1])
        for _ in range(2):
            update(*history[rng.integers(len(history))])
    p = ()
    for j in range(4):
        p = p + (max(sorted(seen[p]), key=lambda a: Q[p, a]),)
    answer = restore(p)
    assert answer in visited
    return (answer, visited)

# Stage 2: each row corresponds to one rule in the joint search.
RULES = ('annual','half_year','multi_window','decay','relative','agreement',
         'state','direction','volatility','cap','recent_skill','unit')
def coefficients(x, e, y):
    """Return twelve rows of weekly coefficients in RULES order."""
    assert len(x) == len(e) == len(y) and np.isfinite([x, e, y]).all()
    # First 52 rows initialize the 29 validation forecasts. No forward fill.
    def history(v):
        return np.lib.stride_tricks.sliding_window_view(v, 52)[:-1]
    X, E, Y = map(history, [x, e, y])

    def slope(w):
        num = (X * E * w).sum(1)
        den = (X * X * w).sum(1)
        return np.clip(num / np.maximum(den, 1e-14), -1, 1)
    a = slope(1.0)
    h = slope(np.arange(52) >= 26)
    q = slope(np.arange(52) >= 39)
    weighted = slope(2 ** (-np.arange(51, -1, -1) / 26))
    rel = slope(Y ** (-2))
    agree = np.where(a * h > 0, a, a * 0.5)
    # The first 14 warm-up origins lack a full state history and are excluded from state fits.
    state = np.full(len(e), np.nan)
    state[14:] = abs(e[13:-1]) > np.median(np.lib.stride_tricks.sliding_window_view(abs(e), 13)[:-2], axis=1)

    def pooled(mask):
        return np.where(mask.sum(1) >= 8, 0.5 * (slope(mask) + a), a)
    byshock = pooled(history(state) == state[52:, None])
    same = pooled(np.sign(X) == np.sign(x[52:, None]))
    vol = a * np.minimum(1, abs(E).mean(1) / np.maximum(abs(E[:, -13:]).mean(1), 1e-12))
    cap = np.median(abs(E), axis=1)
    limit = a * np.minimum(1, cap / np.maximum(abs(a * x[52:]), 1e-12))
    # At t, rolling benefit uses rows before t. Before 13 forecasts exist, retain the full slope.
    benefit = (abs(e[52:]) - abs(e[52:] - a * x[52:])) / y[52:]
    win = a.copy()
    if len(benefit) > 13:
        win[13:] *= np.where(np.lib.stride_tricks.sliding_window_view(benefit, 13)[:-1].sum(1) < 0, 0.5, 1)
    return np.stack([a, h, (a + h + q) / 3, weighted, rel, agree, byshock, same, vol, limit, win, np.ones_like(a)])
