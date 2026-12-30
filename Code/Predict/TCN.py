"""TCN rolling one-week forecasts for Tables 4 and 5.

Rows: T4-04, T4-13, T4-22, T4-31, T5-04, T5-13, T5-22, T5-31.
Run from the project root: python Code/Predict/TCN.py --row T4-04 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read
from Features import grouped
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T4-04', 'T4-13', 'T4-22', 'T4-31', 'T5-04', 'T5-13', 'T5-22', 'T5-31')
TRAINING = read("training.json")
ARCHITECTURE = TRAINING["architecture"]


# =====================================================
# 2. Causal dilated convolution and residual connection
# =====================================================
class CausalBlock(nn.Module):
    """Use two left-padded causal convolutions with a residual connection."""

    def __init__(self, inputs, hidden, dilation, spec):
        super().__init__()
        k = spec['tcn_kernel']
        # Left padding preserves the number of time steps for each dilation.
        self.padding = (k - 1) * dilation
        self.first = nn.Conv1d(inputs, hidden, k, dilation=dilation)
        self.second = nn.Conv1d(hidden, hidden, k, dilation=dilation)
        # A pointwise projection aligns channel counts before residual addition.
        self.projection = nn.Conv1d(inputs, hidden, 1) if inputs != hidden else nn.Identity()
        self.drop = nn.Dropout(spec['dropout'])

    def forward(self, x):
        h = self.drop(F.relu(self.first(F.pad(x, (self.padding, 0)))))
        h = self.drop(F.relu(self.second(F.pad(h, (self.padding, 0)))))
        return F.relu(h + self.projection(x))


# ============================================================
# 3. Stack temporal blocks and predict from the final position
# ============================================================
class TCN(nn.Module):
    def __init__(self, inputs, param, spec):
        super().__init__()
        blocks = []
        channels = inputs
        # Increasing dilation expands the history available to the final position.
        for dilation in spec['tcn_dilations']:
            blocks.append(CausalBlock(channels, param['hidden'], dilation, spec))
            channels = param['hidden']
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, 1)

    def forward(self, x):
        # Conv1d takes [batch, channels, weeks]. The readout uses the last week.
        return self.head(self.body(x.transpose(1, 2))[:, :, -1]).squeeze(-1)

# ============================================================
# 4. Preprocess each historical window without the query label
# ============================================================
def check_loss(loss):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite training loss")


def prepare_inputs(raw, y, indices, query, fit_end):
    """Fit preprocessing on historical rows. Row j uses price j-1 and the lagged features for week j."""
    fill = SimpleImputer(strategy='median', keep_empty_features=True)
    scale = StandardScaler()
    # Start at row 1 because the first row has no previous price. During early
    # stopping, fit_end also excludes the internal validation segment.
    historical = fill.fit_transform(raw[1:fit_end])
    scale.fit(historical)
    x = scale.transform(fill.transform(raw[:query + 1])).astype(np.float32)
    mean = float(y[indices].mean())
    sd = max(float(y[indices].std()), 1e-08)
    return (x, mean, sd)


# ===========================================================
# 5. One forecast origin and its chronological training split
# ===========================================================
def fitpoint(data, params, seed, t):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    y = data['y']
    previous = np.r_[np.nan, y[:-1]]
    # Channel zero is the previous price. Additional columns follow E, A, S order.
    raw = np.column_stack((previous, data['E'], data['A'], data['S']))
    param = params['param']
    indices = np.arange(param['length'], t)
    anchor = previous if params.get('price_anchor') == 'previous_price' else None
    # The last part of the visible history selects the epoch count at this origin.
    # This internal split is separate from the paper's 29-week parameter search.
    split = max(1, int(len(indices) * 0.8))
    train = indices[:split]
    val = indices[split:]
    cut = int(val[0])

    def prepared(ids, fit_end):
        x, mean, sd = prepare_inputs(raw, y, ids, t, fit_end)
        # Scale only the exogenous channels. Anchored models can also use the
        # standard deviation of historical price changes for target normalization.
        x[:, 1:] *= params['exo_scale']
        if anchor is not None and params.get('normalize_price_change'):
            sd = max(float((y[ids] - anchor[ids]).std()), 1e-08)
        return (x, mean, sd)

    # Each tensor has axes [sample, week, channel]. Window j ends at the input
    # row for j, whose price channel holds the observed price from j-1.
    def windows(x, ids):
        return torch.tensor(np.stack([x[j - param['length'] + 1:j + 1] for j in ids]), dtype=torch.float32)

    def labels(ids, mean, sd):
        offset = mean if anchor is None else anchor[ids]
        return torch.tensor((y[ids] - offset) / sd, dtype=torch.float32)
    spec = ARCHITECTURE

    # Reset both network and optimizer so the final refit starts from the same seed.
    def initial():
        torch.manual_seed(seed)
        net = TCN(raw.shape[1], param, spec)
        if params.get('zero_output_init'):
            nn.init.zeros_(net.head.weight)
            nn.init.zeros_(net.head.bias)
        return (net, torch.optim.Adam(net.parameters(), lr=params['lr'], weight_decay=params['decay']))

    # ===========================================
    # 6. Early stopping on the historical holdout
    # ===========================================
    x, mean, sd = prepared(train, cut)
    x_train = windows(x, train)
    x_valid = windows(x, val)
    y_train = labels(train, mean, sd)
    y_valid = labels(val, mean, sd)
    net, opt = initial()
    best = float('inf')
    epoch_best = 0
    stale = 0
    train_at_best = 0.0
    for epoch in range(1, params['epochs'] + 1):
        net.train()
        opt.zero_grad()
        loss = F.mse_loss(net(x_train), y_train)
        check_loss(loss)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        net.eval()
        # Measure holdout loss with dropout disabled. Keep the epoch number
        # that gives the smallest error before the patience limit is reached.
        with torch.inference_mode():
            validation_loss = float(F.mse_loss(net(x_valid), y_valid))
        if validation_loss < best:
            best = validation_loss
            epoch_best = epoch
            stale = 0
            train_at_best = float(loss.detach())
        else:
            stale += 1
        if stale >= params['patience']:
            break

    # =======================================================
    # 7. Refit on all visible observations and predict week t
    # =======================================================
    # Recompute scaling on the expanded history and train for epoch_best passes.
    x, mean, sd = prepared(indices, t)
    x_train = windows(x, indices)
    y_train = labels(indices, mean, sd)
    net, opt = initial()
    for _ in range(epoch_best):
        net.train()
        opt.zero_grad()
        loss = F.mse_loss(net(x_train), y_train)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    net.eval()
    offset = mean if anchor is None else anchor[t]
    with torch.inference_mode():
        # Undo target normalization around the chosen price anchor. Any output
        # shrinkage here precedes the separate group calibration below.
        prediction = float(net(windows(x, [t]))[0]) * sd * params.get('output_shrinkage', 1.0) + offset
        training = float(F.mse_loss(net(x_train), y_train))
    return dict(prediction=prediction, best_epoch=epoch_best, epochs_executed=epoch,
                early_validation_mse=best, training_mse_at_best=train_at_best,
                final_training_mse=training, channels=raw.shape[1])


# =======================================================
# 8. Roll over weeks and seeds, then calibrate the change
# =======================================================
def forecast(key, data, params, end, cache):
    spec = params["grouped"][key]
    local = grouped(data, spec)
    paths = {}
    for seed in TRAINING["seeds"]:
        def one_week(t):
            return fitpoint(local, spec["training"], seed, t)["prediction"]
        values = [cache(f"seed_{seed}", str(t), lambda: one_week(t))
                  for t in range(START, end)]
        paths[seed] = np.asarray(values)
    # Calibrate the predicted change, keeping the previous observed price fixed.
    previous = data["y"][START - 1:end - 1]
    return {seed: previous + spec["scale"] * (path - previous)
            for seed, path in paths.items()}

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
