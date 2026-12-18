"""Deterministic mask designs and local explanations on a common response surface."""
from itertools import combinations, product
import math
from settings import read
import numpy as np

# ===============================================
# 1. Reference weeks and local fitting parameters
# ===============================================
CONFIG = read("explainability.json")
DONORS = tuple(CONFIG["group_reference_indices"])
REFS = tuple(CONFIG["channel_reference_indices"])
SIZES = dict(enumerate(CONFIG["sentiment_pairs_by_size"], start=1))
MASK_SEED = CONFIG["sentiment_mask_seed"]
BANDWIDTH = CONFIG["lime_bandwidth"]
RIDGE = CONFIG["lime_ridge"]

# Each group uses all six validation origins. Channels use the second and fifth.
if not set(REFS).issubset(DONORS) or min(SIZES.values()) < 1:
    raise ValueError("Invalid historical references or mask counts.")


# =====================================================
# 2. Exhaustive masks and complementary sentiment pairs
# =====================================================
def masks(p):
    """Enumerate binary masks with the first input as the most significant bit."""
    return np.array(list(product([0, 1], repeat=p)), dtype=int)


def design(p, exact):
    """Pair each sampled sentiment mask with its complement, including both endpoints."""
    if exact or p == 4:
        return masks(p)
    rng = np.random.default_rng(MASK_SEED)
    selected = {0, (1 << p)-1}
    for k, n in SIZES.items():
        ids = [sum(1 << j for j in js) for js in combinations(range(p), k)]
        if k == p-k:
            ids = [j for j in ids if j < (j ^ ((1 << p)-1))]
        for j in rng.choice(ids, size=n, replace=False):
            selected.update([j, j ^ ((1 << p)-1)])
    return masks(p)[sorted(selected)]


# ================================================
# 3. Exact marginal contributions over all subsets
# ================================================
def shapley(v):
    """Apply exact Shapley weights to a complete game in binary mask order."""
    p = (len(v)-1).bit_length()
    out = np.zeros(p)
    size = np.array([s.bit_count() for s in range(len(v))])
    for j in range(p):
        b = 1 << (p-1-j)
        for s in range(len(v)):
            if s & b:
                continue
            out[j] += (v[s | b]-v[s])/(p*math.comb(p-1, size[s]))
    np.testing.assert_allclose(out.sum(), v[-1]-v[0], atol=1e-12, rtol=0)
    return out


# ====================================
# 4. SHAP, LIME and Shapley regression
# ====================================
def explain(X, y):
    """Constraint-weighted Kernel SHAP, weighted local ridge, and all-subsets weighted LMG."""
    p = X.shape[1]
    size = X.sum(axis=1).astype(int)
    count = np.bincount(size, minlength=p+1)
    cardinal = np.array([math.comb(p, k) for k in range(p+1)])
    # Restore the population frequency for each sampled subset size.
    rep = (cardinal/count)[size]
    use = (size > 0) & (size < p)
    # Full enumeration is exact. Constrain the sampled regression to sum to the response gap.
    if len(X) == 2**p:
        sh = shapley(y)
    else:
        s = size[use]
        w = (p-1)/(count[s]*s*(p-s))
        design0 = X[use, :-1]-X[use, -1:]
        span = y[-1]-y[0]
        target = y[use]-y[0]-X[use, -1]*span
        coeff = np.linalg.lstsq(np.sqrt(w)[:, None]*design0, np.sqrt(w)*target, rcond=None)[0]
        sh = np.r_[coeff, span-coeff.sum()]
    np.testing.assert_allclose(sh.sum(), y[-1]-y[0], rtol=0, atol=1e-12)
    # Reweight each mask size for the sampled design, then fit the LIME surrogate.
    weight = rep*np.exp(-((p-size)/p)**2/(2 * BANDWIDTH**2))
    mx, my = np.average(X, weights=weight, axis=0), np.average(y, weights=weight)
    x = np.sqrt(weight[:, None])*(X-mx)
    yy = np.sqrt(weight)*(y-my)
    denom = yy @ yy
    gram, cross = x.T @ x, x.T @ yy
    lime = np.linalg.solve(gram + RIDGE * np.eye(p), cross)
    lm_r2 = 1-np.linalg.norm(yy-x @ lime)**2/denom if denom > 1e-20 else 0
    # Allocate the unpenalized weighted R-squared over all feature subsets.
    fits = np.zeros(1 << p)
    if denom > 1e-20:
        for m, bits in enumerate(masks(p).astype(bool)):
            if m == 0:
                continue
            rhs = cross[bits]
            b = np.linalg.solve(gram[np.ix_(bits, bits)], rhs)
            fits[m] = (b @ rhs)/denom
    lmgs = shapley(fits)
    assert min(lmgs) > -1e-9
    return sh, lime, np.maximum(lmgs, 0), lm_r2, fits[-1]
