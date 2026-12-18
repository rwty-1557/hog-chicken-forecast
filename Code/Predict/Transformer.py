import math
import torch
from torch import nn


# =======================================
# 1. Self-attention over historical weeks
# =======================================
class Transformer(nn.Module):
    def __init__(self, inputs, param, spec):
        super().__init__()
        width = param['d_model']
        # Embed each week's price and available covariates in one token.
        self.embedding = nn.Linear(inputs, width)
        layer = nn.TransformerEncoderLayer(width, spec['transformer_heads'], dim_feedforward=width * 2, dropout=spec['dropout'], batch_first=True)
        self.body = nn.TransformerEncoder(layer, spec['transformer_layers'], enable_nested_tensor=False)
        self.head = nn.Linear(width, 1)

        # Add fixed sinusoidal positions so the encoder can distinguish week order.
        position = torch.arange(param['length']).float()[:, None]
        divisor = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
        encoding = torch.zeros(param['length'], width)
        encoding[:, 0::2] = torch.sin(position * divisor)
        encoding[:, 1::2] = torch.cos(position * divisor)
        self.register_buffer('positions', encoding[None, :, :])

    # Use the last encoded week to predict the scalar target at this origin.
    def forward(self, x):
        return self.head(self.body(self.embedding(x) + self.positions)[:, -1]).squeeze(-1)
