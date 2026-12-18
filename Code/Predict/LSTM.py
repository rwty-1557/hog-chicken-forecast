from torch import nn


# ==============================================
# 1. Unidirectional LSTM for one-step regression
# ==============================================
# Components.Training supplies [batch, weeks, channels] windows and
# handles the conversion of the scalar network output to a price.
class LSTM(nn.Module):

    def __init__(self, inputs, param, spec):
        super().__init__()
        hidden = param["hidden"]
        self.body = nn.LSTM(inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        output, _ = self.body(x)
        # Read the hidden output at the last available time step in each window.
        return self.head(output[:, -1]).squeeze(-1)
