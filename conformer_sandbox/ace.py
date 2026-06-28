"""Bridge toward ACE (automatic chord estimation).

This is the conceptual hook-up, not a trained model: it wires a feature front-end
-> Conformer encoder -> per-frame chord classifier, so you can run a spectrogram
through and see per-frame chord logits take shape. Training, real labels, CRF/
Viterbi decoding, and a real chord vocabulary come later.

The 25-class "maj-min" vocabulary (12 roots x {maj, min} + "N" for no-chord) is the
standard small ACE label set used by, e.g., the McVicar review and Park et al. (BTC).
"""

from __future__ import annotations

import torch
from torch import nn

from .config import ConformerConfig
from .encoder import ConformerEncoder

# Standard 25-class maj/min vocabulary.
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJMIN_VOCAB = [f"{p}:maj" for p in PITCH_CLASSES] + [f"{p}:min" for p in PITCH_CLASSES] + ["N"]


class ConvSubsampling(nn.Module):
    """Two stride-2 Conv2d layers -> ~1/4 time reduction, as in the paper's front-end.

    Input  (B, T, n_mels) -> output (B, T//4, d_model).
    """

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        # after two stride-2 convs over the mel axis, features = ceil(n_mels/4)
        feat = -(-n_mels // 4)
        self.proj = nn.Linear(d_model * feat, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, n_mels) -> (B, 1, T, n_mels)
        x = x.unsqueeze(1)
        x = self.conv(x)                       # (B, d_model, T//4, n_mels//4)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        return self.proj(x)                    # (B, T//4, d_model)


class ConformerACE(nn.Module):
    """Front-end -> Conformer encoder -> per-frame chord head.

    With ``subsample=False`` the time axis is preserved (a linear projection maps
    n_mels -> d_model), which keeps frame-to-label alignment trivial for a first look.
    """

    def __init__(
        self,
        cfg: ConformerConfig,
        n_mels: int = 80,
        num_classes: int = len(MAJMIN_VOCAB),
        subsample: bool = False,
    ) -> None:
        super().__init__()
        self.subsample = subsample
        if subsample:
            self.frontend = ConvSubsampling(n_mels, cfg.d_model)
        else:
            self.frontend = nn.Linear(n_mels, cfg.d_model)
        self.encoder = ConformerEncoder.from_config(cfg)
        self.head = nn.Linear(cfg.d_model, num_classes)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        # x: (B, T, n_mels) -> logits (B, T', num_classes)
        x = self.frontend(x)
        if self.subsample and lengths is not None:
            lengths = -(-lengths // 4)  # match the 1/4 subsampling
        x, _ = self.encoder(x, lengths)
        return self.head(x)
