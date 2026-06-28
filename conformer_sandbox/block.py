"""A single Conformer block — the "macaron" sandwich.

    x = x + 0.5 * FFN(x)          # half-step feed-forward
    x = x +       MHSA(x)         # global, attention
    x = x +       Conv(x)         # local, convolution
    x = x + 0.5 * FFN(x)          # half-step feed-forward
    x = LayerNorm(x)

This ordering and the 0.5 residual scaling on the FFNs match
``torchaudio.models.Conformer`` (``convolution_first=False``), so a block here is
numerically equivalent to a torchaudio ``ConformerLayer`` given the same weights.
"""

from __future__ import annotations

import torch
from torch import nn

from .conv_module import ConvolutionModule
from .ffn import FeedForwardModule
from .mhsa import MultiHeadSelfAttention


class ConformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(d_model, ffn_dim, dropout)
        self.final_ln = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor:
        # x: (B, T, d_model)
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x, key_padding_mask=key_padding_mask, return_attn=return_attn)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        x = self.final_ln(x)
        return x
