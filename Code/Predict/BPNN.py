"""BPNN price forecast for Table 3.

Rows: T3-06, T3-15.
Run from the project root: python Code/Predict/BPNN.py --row T3-06 --smoke
"""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from settings import START, read
import math
import numpy as np
import torch
from torch import nn


# ====================================
# 1. Row selection and frozen settings
# ====================================
ROWS = ('T3-06', 'T3-15')
TRAINING = read("training.json")
PARAMS = TRAINING["bpnn"]

# The leading dimension indexes independent parameter sets. Each seed
# sees the same standardized history and has its own weights and biases.
class Bank(nn.Module):
    def __init__(self):
        super().__init__()
        self.seeds = PARAMS["seeds"]
        self.p = nn.ParameterDict()
        self.make("dense", PARAMS["length"], PARAMS["width"])
        self.make("out", PARAMS["width"], 1)

    # Derive a separate initialization stream for each layer and seed.
    def make(self, name, d, out):
        weights = [torch.empty((d,out)).uniform_(-1/math.sqrt(d), 1/math.sqrt(d),
                   generator=torch.Generator().manual_seed(seed*1009 + len(self.p))) for seed in self.seeds]
        self.p[name] = nn.Parameter(torch.stack(weights))
        self.p[name+"_b"] = nn.Parameter(torch.zeros((len(self.seeds),1,out)))

    def affine(self, name, x):
        shape = x.shape
        return (torch.bmm(x.reshape(shape[0], -1, shape[-1]), self.p[name])
                +self.p[name+"_b"]).reshape(*shape[:-1],-1)

    # Expand the shared input across seeds, then flatten each price window.
    def forward(self, x):
        x = x[None].expand(len(self.seeds), -1, -1, -1)
        hidden = torch.tanh(self.affine("dense", x.flatten(2)))
        return self.affine("out", hidden).squeeze(-1)


# ===============================================
# 2. Joint execution of independent training runs
# ===============================================
def train(x, y):
    model = Bank()
    opt = torch.optim.Adam(model.parameters(), lr=PARAMS['lr'], foreach=True)
    for _ in range(PARAMS['epochs']):
        opt.zero_grad(set_to_none=True)
        # Average over examples within each seed, then add the losses. Each set
        # of parameters receives gradients only from its own predictions.
        loss = ((model(x) - y) ** 2).mean(dim=1).sum()
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict(model, x):
    with torch.inference_mode():
        return model(x).cpu().numpy().T.astype(float)


# ========================================
# 3. Rolling forecasts and inverse scaling
# ========================================
def rolling(data, start, end):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    y = data['y']
    p = PARAMS['length']
    raw = np.lib.stride_tricks.sliding_window_view(y, p)
    result = []
    for t in range(start, end):
        # Window i contains y[i:i+p] and predicts y[i+p]. The last available
        # training label is y[t-1], and window t-p is the query for week t.
        samples = raw[:t - p]
        labels = y[p:t]
        # Estimate lag-wise and target statistics again at each origin.
        mean = samples.mean(axis=0)
        scale = np.maximum(samples.std(axis=0), 1e-08)
        ym = labels.mean()
        ys = max(labels.std(), 1e-08)
        X = torch.tensor(((samples - mean) / scale)[..., None], dtype=torch.float32)
        Q = torch.tensor(((raw[t - p:t - p + 1] - mean) / scale)[..., None], dtype=torch.float32)
        Y = torch.tensor((labels - ym) / ys, dtype=torch.float32)
        result.append(predict(train(X, Y), Q)[0] * ys + ym)
    # Each run returns one row per seed and one column per forecast week.
    return np.asarray(result).T


# ===================================================
# 4. Return separate paths for the five trained seeds
# ===================================================
def forecast(key, data, params, end, cache):
    values = rolling(data, START, end)
    return dict(zip(PARAMS["seeds"], values, strict=True))

if __name__ == "__main__":
    from Execution import run_single
    run_single(ROWS, forecast)
