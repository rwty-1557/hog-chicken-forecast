import torch
from torch import nn


# ==================================================
# 1. Bidirectional encoding of the historical window
# ==================================================
# Both directions operate within the same observed lookback window.
# Each direction contributes one hidden vector to the regression head.
class BiLSTM(nn.Module):

    def __init__(self, inputs, param, spec):
        super().__init__()
        hidden = param["hidden"]
        self.body = nn.LSTM(inputs, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        # Use the final state from each direction, including the reverse pass.
        _, (h, _) = self.body(x)
        return self.head(torch.cat((h[0], h[1]), dim=-1)).squeeze(-1)
