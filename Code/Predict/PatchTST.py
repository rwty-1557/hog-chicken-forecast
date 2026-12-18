import torch
from torch import nn


# ============================================
# 1. Temporal patch construction and attention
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
