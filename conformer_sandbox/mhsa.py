"""Multi-head self-attention module (vanilla attention, step 1).

This is the *vanilla* version: a pre-norm wrapper around
``torch.nn.MultiheadAttention`` (absolute/learned positions implied by the
upstream front-end). It matches ``torchaudio.models.Conformer`` exactly, which
is what lets us weight-copy and check numerical parity.

The Conformer paper (arXiv:2005.08100) actually uses Transformer-XL *relative*
positional encoding here. Swapping this module for a relative-position variant
is the intended "modify the model" exercise (see notebooks/02).

For visualization we can ask the attention layer to return its per-head weights
(shape (B, num_heads, T, T)); they are cached on ``.last_attn`` for convenience.
"""

from __future__ import annotations

import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        # Populated when forward(..., return_attn=True); handy for heatmaps.
        self.last_attn: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> torch.Tensor:
        # x: (B, T, d_model). key_padding_mask: (B, T) with True == padding.
        h = self.ln(x)
        attn_out, attn_weights = self.attn(
            h, h, h,
            key_padding_mask=key_padding_mask,
            need_weights=return_attn,
            average_attn_weights=False,  # keep per-head weights for viz
        )
        if return_attn:
            self.last_attn = attn_weights  # (B, num_heads, T, T)
        return self.drop(attn_out)
