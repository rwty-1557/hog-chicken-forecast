"""Use only values available before the forecast origin."""
import numpy as np
import pandas as pd


# ============================================
# 1. Transform an already lagged feature group
# ============================================
def feature(d, k, mode):
    x = pd.DataFrame(d[k])
    if mode == 'fast':
        return x.ewm(span=3, adjust=False).mean().to_numpy()
    # The loader has already applied one lag. This shift adds a second week.
    if mode == 'lag2':
        return x.shift(1).to_numpy()
    if mode == 'smooth':
        return x.rolling(4 if k == 'E' else 2, min_periods=1).mean().to_numpy()
    # The timed specification delays economic data, smooths activity and
    # preserves the aligned sentiment values.
    if mode == 'timed':
        if k == 'E':
            return x.shift(2).rolling(4, min_periods=1).mean().to_numpy()
        if k == 'A':
            return x.ewm(halflife=2, adjust=False).mean().to_numpy()
        return x.to_numpy()

    # Use the preceding 26 rows to estimate the center and scale before clipping.
    if mode in ['robust', 'compact']:
        hist = x.shift().rolling(26, min_periods=8)
        z = ((x - hist.mean()) / hist.std().clip(lower=1e-06)).clip(-2.5, 2.5)
        if mode == 'robust':
            return z.to_numpy()
        if x.shape[1] == 1:
            return z.rolling(3, min_periods=1).mean().to_numpy()
        # Compact mode selects a channel using three 60-week training segments.
        # Penalize variation in correlations across segments.
        b = z.rolling(3, min_periods=1).mean()
        corr = np.array([b.iloc[a:a + 60].corrwith(pd.Series(d['delta'], index=b.index).iloc[a:a + 60]).fillna(0).values for a in (21, 81, 141)])
        rank = np.abs(corr.mean(0)) - 0.5 * corr.std(0)
        return b[[int(rank.argmax())]].to_numpy()
    if mode == 'raw':
        return x.to_numpy()
    raise ValueError(mode)


# ==============================================
# 2. Build the inputs for one grouped comparator
# ==============================================
def grouped(data, spec):
    count = spec["group"]
    # A single mode applies to every selected group. A plus-separated string
    # assigns distinct modes in economic, activity and sentiment order.
    modes = spec["input_mode"].split("+")
    if len(modes) == 1:
        modes *= count
    selected = data.copy()
    for key, mode in zip("EAS"[:count], modes, strict=True):
        selected[key] = feature(data, key, mode)
    # Empty matrices keep a common concatenation interface for all four input groups.
    for key in "EAS"[count:]:
        selected[key] = np.empty((len(data["y"]), 0))
    return selected
