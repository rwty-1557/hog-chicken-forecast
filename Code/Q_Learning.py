"""Topic decisions with a terminal choice of correction rule or a fixed rule."""
from settings import read
from collections import defaultdict
import numpy as np

CONFIG = read('q_search.json')
RATE, DISCOUNT, BUDGET = (CONFIG['rate'], CONFIG['discount'], CONFIG['budget'])
start, stop = (CONFIG['epsilon_initial'], CONFIG['epsilon_end'])
weight = CONFIG['weight']
strategies = ['fixed']
folds = np.arange(9)[None, :] + 5 * np.arange(5)[:, None]


# ======================================================
# 1. Search the nonempty topic masks and available rules
# ======================================================
def episode_search(tag, seed, base, reward_record, strategies=strategies, budget=BUDGET, return_rule=False):
    """Choose a topic mask with an optional terminal rule and return its query trace."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(8).tolist()
    n = len(strategies)
    Q = defaultdict(float)
    seen = set()
    taken = defaultdict(set)
    log = []
    history = []
    remaining = {}

    def path_for(k, j):
        st = 0
        seq = []
        for t, i in enumerate(order):
            a = k >> i & 1
            seq.append(((t, st), a))
            st |= a << i
        return seq + [((8, st), j)]

    def update(seq, score):
        # Backward Q-learning replay. Only observed actions have valid continuation values.
        target = score
        for st, action in reversed(seq):
            taken[st].add(action)
            Q[st, action] += RATE * (target - Q[st, action])
            target = DISCOUNT * max((Q[st, a] for a in taken[st]))

    def available(depth, mask):
        key = (depth, mask)
        if key not in remaining:
            remaining[key] = ((1 << 8 - depth) - int(mask == 0)) * n
        return remaining[key]>0

    def choose(ep):
        # Explore untried branches and then use epsilon-greedy Q-values.
        eps = start + (stop - start) * ep / budget
        mask = 0
        for depth, i in enumerate(order):
            st = (depth, mask)
            options = [a for a in (0, 1) if available(depth + 1, mask | a << i)]
            fresh = [a for a in options if a not in taken[st]]
            if fresh:
                a = int(rng.choice(fresh))
            elif rng.random()<eps:a=int(rng.choice(options))
            else:a=max(options,key=lambda a:Q[st,a])
            mask |= a << i
        options = [j for j in range(n) if (mask, j) not in seen]
        return (mask, int(rng.choice(options)))
    for ep in range(budget):
        # Start at all topics with each candidate policy as a common reference.
        k, j = (255, ep) if ep < n else choose(ep)
        assert k > 0 and (k, j) not in seen
        seq = path_for(k, j)
        seen.add((k, j))
        for state, action in seq:
            available(*state)
            remaining[state] -= 1
            assert remaining[state] >= 0
        value, ape = reward_record(tag, k, j)
        gain = base - value
        history.append((seq, gain))
        update(seq, gain)
        for _ in range(2):
            update(*history[int(rng.integers(len(history)))])
        log.append((tag, seed, ep + 1, k, j, strategies[j], value, ape, gain, Q[(0, 0), seq[0][1]]))
    mask = 0
    # Extract the greedy policy, not the single largest observed reward.
    for depth, i in enumerate(order):
        st = (depth, mask)
        a = max(sorted(taken[st]), key=lambda a: Q[st, a])
        mask |= a << i
    st = (8, mask)
    j = max(sorted(taken[st]), key=lambda a: Q[st, a])
    assert (mask, j) in seen
    v, mape = reward_record(tag, mask, j)
    return ((mask, j) if return_rule else mask, log)


# =============================================================
# 2. Apply the news bound and validate proposed topic deletions
# =============================================================
def select(tag, f, prev, y):
    """Gate deletions on both chronological halves and each single-topic add-back."""
    assert f.shape == (256, 29)
    shift = abs(f[255] - f[0]) / prev
    # A current shift needs only the two available forecasts and last week's price.
    m = prev * np.array([np.median(shift[:i + 1]) for i in range(29)])
    errors = abs(f[0] + np.clip(f - f[0], -m, m) - y) * 100 / y
    windows = errors[:, folds].mean(2)
    L = weight * errors.mean(1) + (1 - weight) * np.sort(windows, axis=1)[:, -2:].mean(1)
    M = errors.mean(1)
    g = errors[255] - errors
    H = np.stack([g[:, :14].mean(1), g[:, 14:].mean(1)], 1)
    valid = (H.min(1) > 0) & (L < L[255])
    valid[255] = True
    # Require the same three improvements against each single-topic add-back.
    valid[0] = False  # Mask zero is reserved for computing the news bound.
    keep = valid.copy()
    for k in range(1, 255):
        for i in range(8):
            if not k & 1 << i:
                other = k | 1 << i
                keep[k] &= bool((H[k] > H[other]).all() and L[k] < L[other])
    score = np.where(keep, L, L[255] + abs(L - L[255]) + 1e-08)

    def reward_record(tag, k, action):
        return (score[k], M[k])
    wins = []
    for seed in CONFIG['seeds']:
        k, steps = episode_search(tag, seed, L[255], reward_record)
        wins.append(k if keep[k] else 255)
    best = min(wins, key=lambda k: (score[k], -k.bit_count(), k))
    return (best, float(np.median(shift)), wins, L, keep)
