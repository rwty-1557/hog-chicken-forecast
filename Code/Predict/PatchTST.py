"""PatchTST rolling one-week forecasts for Tables 4 and 5.

Rows: T4-07, T4-16, T4-25, T4-34, T5-07, T5-16, T5-25, T5-34.
Run from the project root: python Code/Predict/PatchTST.py --row T4-07 --smoke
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
ROWS = ('T4-07', 'T4-16', 'T4-25', 'T4-34', 'T5-07', 'T5-16', 'T5-25', 'T5-34')
TRAINING = read("training.json")
ARCHITECTURE = TRAINING["architecture"]


# ============================================
# 2. Temporal patch construction and attention
# ============================================
class PatchTST(nn.Module):

    def __init__(self, inputs, param, spec):
        super().__init__()
        width = spec["attention_width"]
        layer = nn.TransformerEncoderLayer(width, spec["transformer_heads"], 2 * width,
                                           dropout=spec["dropout"], batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

        self.patch = spec["patch_length"]
        self.stride = spec["patch_stride"]
        self.embedding = nn.Linear(self.patch, width)
        # Count the complete patches in one lookback window. Each gets a learned
        # position and contributes its full embedding to the final readout.
        count = (param["length"] - self.patch) // self.stride + 1
        self.position = nn.Parameter(torch.zeros(1, count, width))
        self.head = nn.Linear(count * width, 1)
        self.mix = None
        # Initialize the optional covariate adjustment at zero so the first
        # forward pass uses only the lagged price channel.
        if inputs > 1:
            self.mix = nn.Linear(inputs - 1, 1, bias=False)
            nn.init.zeros_(self.mix.weight)

    # Project the additional channels into a single price adjustment per week.
    def forward(self, x):
        price = x[:, :, :1]
        if self.mix is not None:
            price = price + self.mix(x[:, :, 1:])
        # Unfold overlapping time windows before embedding each patch as a token.
        patches = price[:, :, 0].unfold(1, self.patch, self.stride)
        tokens = self.embedding(patches) + self.position
        return self.head(self.encoder(tokens).flatten(1)).squeeze(-1)

# ============================================================
# 3. Preprocess each historical window without the query label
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
# 4. One forecast origin and its chronological training split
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
        net = PatchTST(raw.shape[1], param, spec)
        if params.get('zero_output_init'):
            nn.init.zeros_(net.head.weight)
            nn.init.zeros_(net.head.bias)
        return (net, torch.optim.Adam(net.parameters(), lr=params['lr'], weight_decay=params['decay']))

    # ===========================================
    # 5. Early stopping on the historical holdout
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
    # 6. Refit on all visible observations and predict week t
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
# 7. Roll over weeks and seeds, then calibrate the change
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
