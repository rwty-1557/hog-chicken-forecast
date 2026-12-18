from torch.nn import functional as F
from torch import nn


# =====================================================
# 1. Causal dilated convolution and residual connection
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
# 2. Stack temporal blocks and predict from the final position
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
