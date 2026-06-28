"""Feed-forward module (the "bread" of the macaron sandwich).

Structure (matches torchaudio's ``_FeedForwardModule``):

    LayerNorm -> Linear(d, ffn) -> Swish -> Dropout -> Linear(ffn, d) -> Dropout

The Conformer block applies this with a *half-step* residual (output * 0.5),
which is the "macaron" trick from Lu et al.'s Macaron-Net: two half FFNs around
the attention/conv core instead of one full FFN after it.
"""

from __future__ import annotations

import torch
from torch import nn


class FeedForwardModule(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.act = nn.SiLU()  # SiLU == Swish
        self.drop1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)  ->  (B, T, d_model)
        x = self.ln(x)
        x = self.act(self.linear1(x))
        x = self.drop1(x)
        x = self.linear2(x)
        x = self.drop2(x)
        return x
