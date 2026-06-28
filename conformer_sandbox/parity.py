"""Bridge to ``torchaudio.models.Conformer`` for numerical parity checks.

Our modules are laid out to mirror torchaudio's, so we can copy weights
leaf-by-leaf and confirm the two implementations produce identical output (in
eval mode). This is both a correctness test and a map of the correspondence
between our readable code and the reference implementation.

    ref = build_reference(cfg)                 # torchaudio Conformer
    enc = ConformerEncoder.from_config(cfg)    # ours
    copy_encoder_from_torchaudio(enc, ref)
    # now enc and ref agree to floating-point tolerance
"""

from __future__ import annotations

import torch

from .block import ConformerBlock
from .config import ConformerConfig
from .encoder import ConformerEncoder


def build_reference(cfg: ConformerConfig):
    """Construct the equivalent ``torchaudio.models.Conformer`` (the encoder stack)."""
    import torchaudio

    return torchaudio.models.Conformer(
        input_dim=cfg.d_model,
        num_heads=cfg.num_heads,
        ffn_dim=cfg.ffn_dim,
        num_layers=cfg.num_layers,
        depthwise_conv_kernel_size=cfg.conv_kernel_size,
        dropout=cfg.dropout,
    )


def _copy(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    dst.load_state_dict(src.state_dict())


def copy_block_from_torchaudio(block: ConformerBlock, ta_layer: torch.nn.Module) -> None:
    """Copy one torchaudio ``ConformerLayer``'s weights into our ``ConformerBlock``."""
    # First feed-forward: sequential = [LayerNorm, Linear, SiLU, Dropout, Linear, Dropout]
    _copy(block.ffn1.ln, ta_layer.ffn1.sequential[0])
    _copy(block.ffn1.linear1, ta_layer.ffn1.sequential[1])
    _copy(block.ffn1.linear2, ta_layer.ffn1.sequential[4])

    # Self-attention: pre-norm + MultiheadAttention
    _copy(block.mhsa.ln, ta_layer.self_attn_layer_norm)
    _copy(block.mhsa.attn, ta_layer.self_attn)

    # Convolution module: layer_norm + sequential[Conv1d, GLU, Conv1d, BatchNorm1d, SiLU, Conv1d, Dropout]
    _copy(block.conv.ln, ta_layer.conv_module.layer_norm)
    _copy(block.conv.pointwise1, ta_layer.conv_module.sequential[0])
    _copy(block.conv.depthwise, ta_layer.conv_module.sequential[2])
    _copy(block.conv.bn, ta_layer.conv_module.sequential[3])
    _copy(block.conv.pointwise2, ta_layer.conv_module.sequential[5])

    # Second feed-forward
    _copy(block.ffn2.ln, ta_layer.ffn2.sequential[0])
    _copy(block.ffn2.linear1, ta_layer.ffn2.sequential[1])
    _copy(block.ffn2.linear2, ta_layer.ffn2.sequential[4])

    # Final layer norm
    _copy(block.final_ln, ta_layer.final_layer_norm)


def copy_encoder_from_torchaudio(encoder: ConformerEncoder, ta_conformer: torch.nn.Module) -> None:
    """Copy every layer's weights from a torchaudio Conformer into our encoder."""
    ours = list(encoder.layers)
    theirs = list(ta_conformer.conformer_layers)
    if len(ours) != len(theirs):
        raise ValueError(f"layer count mismatch: ours={len(ours)} torchaudio={len(theirs)}")
    for block, ta_layer in zip(ours, theirs):
        copy_block_from_torchaudio(block, ta_layer)
