"""Conformer encoder sandbox.

A from-scratch, readable implementation of the Conformer encoder
(Gulati et al. 2020, arXiv:2005.08100), built to be inspected, visualized,
and modified — with the eventual target of ACE (automatic chord estimation).

The sub-modules deliberately mirror the structure of
``torchaudio.models.Conformer`` so that weights can be copied across and the
two implementations checked for numerical parity (see ``parity.py``).

Start here:
    >>> from conformer_sandbox import ConformerEncoder, ConformerConfig, synth_batch
    >>> cfg = ConformerConfig.tiny()
    >>> enc = ConformerEncoder.from_config(cfg).eval()
    >>> x, lengths = synth_batch(batch=2, time=50, dim=cfg.d_model)
    >>> y, _ = enc(x, lengths)
    >>> y.shape
    torch.Size([2, 50, 144])
"""

from .config import ConformerConfig
from .ffn import FeedForwardModule
from .mhsa import MultiHeadSelfAttention
from .conv_module import ConvolutionModule
from .block import ConformerBlock
from .encoder import ConformerEncoder
from .synth import synth_batch, synth_logmel

__all__ = [
    "ConformerConfig",
    "FeedForwardModule",
    "MultiHeadSelfAttention",
    "ConvolutionModule",
    "ConformerBlock",
    "ConformerEncoder",
    "synth_batch",
    "synth_logmel",
]
