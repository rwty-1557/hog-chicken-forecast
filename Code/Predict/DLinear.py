import torch
from torch.nn import functional as F
from torch import nn


# ================================================
# 1. Separate linear maps for trend and deviations
# ================================================
class DLinear(nn.Module):
    def __init__(self, inputs, param, spec):
        super().__init__()
        self.kernel = param['kernel']
        length = param['length']
        # The two time projections are shared across input channels.
        self.seasonal = nn.Linear(length, 1)
        self.trend = nn.Linear(length, 1)
        self.head = nn.Linear(inputs, 1)
        # Initialize the channel readout on price alone. Training can then learn
        # how much to use the remaining covariates.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[0, 0] = 1.0
            self.head.bias.zero_()

    # Smooth each channel over the observed window. Replicating the endpoints
    # keeps the trend and deviation series aligned for subtraction.
    def forward(self, x):
        series = x.transpose(1, 2)
        smooth = F.avg_pool1d(F.pad(series, (self.kernel // 2, self.kernel // 2), mode='replicate'), self.kernel, stride=1)
        channel = self.seasonal(series - smooth).squeeze(-1) + self.trend(smooth).squeeze(-1)
        return self.head(channel).squeeze(-1)
