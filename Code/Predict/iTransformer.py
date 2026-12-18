from torch import nn


# =============================
# 1. Attention across variables
# =============================
class iTransformer(nn.Module):

    def __init__(self, inputs, param, spec):
        super().__init__()
        width = spec["attention_width"]
        layer = nn.TransformerEncoderLayer(width, spec["transformer_heads"], 2 * width,
                                           dropout=spec["dropout"], batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)

        # Each token embeds one channel's complete lookback history.
        self.embedding = nn.Linear(param["length"], width)
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        # Transpose [batch, weeks, channels] so attention runs across channels.
        # Token zero represents the lagged price and supplies the final readout.
        tokens = self.embedding(x.transpose(1, 2))
        return self.head(self.encoder(tokens)[:, 0]).squeeze(-1)
