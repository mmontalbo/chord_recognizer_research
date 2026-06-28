"""Convolution module — the Conformer's signature contribution.

It interleaves a *local* depthwise convolution between the global self-attention
and the FFN, so each block models both long-range (attention) and short-range
(conv) dependencies. Structure (matches torchaudio's ``_ConvolutionModule``):

    LayerNorm
    -> Pointwise Conv1d (d -> 2d)   # channel mixing / expansion
    -> GLU (halves channels back to d)
    -> Depthwise Conv1d (d -> d, groups=d, kernel=k)   # the local temporal op
    -> BatchNorm1d
    -> Swish
    -> Pointwise Conv1d (d -> d)
    -> Dropout

Conv1d operates over channels, so we transpose (B, T, d) <-> (B, d, T) around it.
"""

from __future__ import annotations

import torch
from torch import nn


class ConvolutionModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.0) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd for symmetric padding, got {kernel_size}")
        self.ln = nn.LayerNorm(d_model)
        # GLU expects 2x channels then gates down to d.
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,  # depthwise: one filter per channel
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()  # Swish
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d_model)
        x = self.ln(x)
        x = x.transpose(1, 2)          # (B, d_model, T) for Conv1d
        x = self.pointwise1(x)         # (B, 2d, T)
        x = self.glu(x)                # (B, d, T)
        x = self.depthwise(x)          # (B, d, T)
        x = self.bn(x)
        x = self.act(x)
        x = self.pointwise2(x)         # (B, d, T)
        x = self.drop(x)
        return x.transpose(1, 2)       # back to (B, T, d_model)
