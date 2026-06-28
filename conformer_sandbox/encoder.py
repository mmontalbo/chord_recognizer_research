"""The Conformer encoder: a stack of Conformer blocks.

This mirrors the *core* of ``torchaudio.models.Conformer`` — it operates on an
input already projected to ``d_model`` (shape ``(B, T, d_model)``) and returns the
same shape. The paper's front-end (SpecAugment + conv subsampling + linear) lives
separately in ``frontend.py`` so the part we parity-test stays clean.

``forward`` optionally takes per-example ``lengths`` and builds a key-padding mask,
matching torchaudio's interface ``forward(input, lengths) -> (output, lengths)``.
"""

from __future__ import annotations

import torch
from torch import nn

from .block import ConformerBlock
from .config import ConformerConfig


def lengths_to_padding_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) int lengths -> (B, max_len) bool mask where True marks padding."""
    device = lengths.device
    idx = torch.arange(max_len, device=device).expand(lengths.shape[0], max_len)
    return idx >= lengths.unsqueeze(1)


class ConformerEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList(
            ConformerBlock(d_model, num_heads, ffn_dim, conv_kernel_size, dropout)
            for _ in range(num_layers)
        )

    @classmethod
    def from_config(cls, cfg: ConformerConfig) -> "ConformerEncoder":
        return cls(
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            ffn_dim=cfg.ffn_dim,
            num_layers=cfg.num_layers,
            conv_kernel_size=cfg.conv_kernel_size,
            dropout=cfg.dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # x: (B, T, d_model)
        key_padding_mask = None
        if lengths is not None:
            key_padding_mask = lengths_to_padding_mask(lengths, x.shape[1])
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask, return_attn=return_attn)
        return x, lengths

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def attention_maps(self) -> list[torch.Tensor]:
        """Per-layer attention weights from the most recent return_attn=True pass.

        Each entry has shape (B, num_heads, T, T). Run forward(..., return_attn=True)
        first.
        """
        return [
            layer.mhsa.last_attn
            for layer in self.layers
            if layer.mhsa.last_attn is not None
        ]
