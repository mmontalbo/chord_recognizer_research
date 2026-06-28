"""Numerical parity vs torchaudio.models.Conformer.

Because our modules mirror torchaudio's layer structure, copying weights across
should make the two produce identical output (in eval mode, dropout off).
"""

import pytest
import torch

from conformer_sandbox import ConformerConfig, ConformerEncoder
from conformer_sandbox.parity import build_reference, copy_encoder_from_torchaudio
from conformer_sandbox.synth import synth_batch

CONFIGS = {
    "tiny-2L": ConformerConfig(d_model=144, num_heads=4, ffn_dim=576, num_layers=2, dropout=0.0),
    "single-block": ConformerConfig(d_model=64, num_heads=4, ffn_dim=128, num_layers=1, dropout=0.0),
    "wide-1L": ConformerConfig(d_model=256, num_heads=8, ffn_dim=1024, num_layers=1, dropout=0.0),
}


@pytest.mark.parametrize("name", list(CONFIGS))
def test_output_matches_torchaudio(name):
    cfg = CONFIGS[name]
    torch.manual_seed(0)

    ref = build_reference(cfg).eval()
    enc = ConformerEncoder.from_config(cfg).eval()
    copy_encoder_from_torchaudio(enc, ref)

    x, lengths = synth_batch(batch=3, time=40, dim=cfg.d_model, seed=1)
    with torch.no_grad():
        ours, _ = enc(x, lengths)
        theirs, _ = ref(x, lengths)

    assert ours.shape == theirs.shape
    assert torch.allclose(ours, theirs, atol=1e-5, rtol=1e-4), (
        f"max abs diff = {(ours - theirs).abs().max().item():.3e}"
    )


@pytest.mark.parametrize("name", list(CONFIGS))
def test_param_count_matches_torchaudio(name):
    cfg = CONFIGS[name]
    ref = build_reference(cfg)
    enc = ConformerEncoder.from_config(cfg)
    ref_params = sum(p.numel() for p in ref.parameters())
    assert enc.num_parameters() == ref_params
