"""Configuration + size presets for the Conformer encoder.

The S/M/L numbers come from Table 1 of the Conformer paper (arXiv:2005.08100).
``tiny`` is not from the paper — it is a fast preset for interactive poking.

Note on the convolution kernel: the paper reports a depthwise kernel of 32, but
32 is even and would require asymmetric padding. Every mainstream implementation
(incl. ``torchaudio``) uses 31 so the padding ``(k-1)//2`` is symmetric and the
sequence length is preserved. We default to 31 for parity and call it out here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConformerConfig:
    d_model: int = 144          # encoder (and attention) dimension
    num_heads: int = 4          # multi-head self-attention heads
    ffn_dim: int = 576          # feed-forward hidden dim (paper uses 4 * d_model)
    num_layers: int = 16        # number of Conformer blocks
    conv_kernel_size: int = 31  # depthwise conv kernel (paper: 32 -> 31 in practice)
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.conv_kernel_size % 2 == 0:
            raise ValueError(
                f"conv_kernel_size must be odd for symmetric padding, got {self.conv_kernel_size}"
            )

    # --- presets ---------------------------------------------------------
    @classmethod
    def tiny(cls) -> "ConformerConfig":
        """Fast preset for interactive exploration (not from the paper)."""
        return cls(d_model=144, num_heads=4, ffn_dim=576, num_layers=2)

    @classmethod
    def small(cls) -> "ConformerConfig":
        """Conformer (S): ~10.3M encoder params."""
        return cls(d_model=144, num_heads=4, ffn_dim=576, num_layers=16)

    @classmethod
    def medium(cls) -> "ConformerConfig":
        """Conformer (M): ~30.7M encoder params."""
        return cls(d_model=256, num_heads=4, ffn_dim=1024, num_layers=16)

    @classmethod
    def large(cls) -> "ConformerConfig":
        """Conformer (L): ~118.8M encoder params."""
        return cls(d_model=512, num_heads=8, ffn_dim=2048, num_layers=17)
