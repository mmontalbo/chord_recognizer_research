"""Synthetic inputs so you can poke the model with zero data setup.

``synth_batch`` makes a random tensor already at ``d_model`` width — exactly what
``ConformerEncoder`` consumes. ``synth_logmel`` makes a more realistic
log-mel-spectrogram-shaped tensor ``(B, T, n_mels)`` for the front-end / ACE notebook.
"""

from __future__ import annotations

import torch


def synth_batch(
    batch: int = 2,
    time: int = 50,
    dim: int = 144,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random encoder input.

    Returns (x, lengths) with x: (batch, time, dim), lengths: (batch,) all == time.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, time, dim, generator=g).to(device)
    lengths = torch.full((batch,), time, dtype=torch.long, device=device)
    return x, lengths


def synth_logmel(
    batch: int = 2,
    time: int = 100,
    n_mels: int = 80,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random log-mel-spectrogram-shaped input, (batch, time, n_mels).

    Values are shifted/scaled into a roughly log-mel range (negative, ~[-40, 5]).
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, time, n_mels, generator=g) * 8.0 - 20.0
    lengths = torch.full((batch,), time, dtype=torch.long)
    return x.to(device), lengths.to(device)
