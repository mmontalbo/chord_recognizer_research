"""Shape / wiring sanity checks that don't require torchaudio."""

import torch

from conformer_sandbox import ConformerConfig, ConformerEncoder, synth_batch, synth_logmel
from conformer_sandbox.ace import MAJMIN_VOCAB, ConformerACE
from conformer_sandbox.hooks import capture


def test_encoder_preserves_shape():
    cfg = ConformerConfig.tiny()
    enc = ConformerEncoder.from_config(cfg).eval()
    x, lengths = synth_batch(batch=2, time=50, dim=cfg.d_model)
    y, out_lengths = enc(x, lengths)
    assert y.shape == x.shape
    assert torch.equal(out_lengths, lengths)


def test_small_preset_param_count():
    # The paper's Conformer (S) is ~10.3M params for the FULL model (conv-subsampling
    # front-end + 16-block encoder + single-LSTM decoder). Our ConformerEncoder is the
    # block stack ONLY, so ~7.8M is expected; the parity test pins it to torchaudio exactly.
    enc = ConformerEncoder.from_config(ConformerConfig.small())
    n = enc.num_parameters()
    assert 7_000_000 < n < 9_000_000, n


def test_attention_maps_shape():
    cfg = ConformerConfig.tiny()
    enc = ConformerEncoder.from_config(cfg).eval()
    x, lengths = synth_batch(batch=2, time=30, dim=cfg.d_model)
    enc(x, lengths, return_attn=True)
    maps = enc.attention_maps()
    assert len(maps) == cfg.num_layers
    assert maps[0].shape == (2, cfg.num_heads, 30, 30)


def test_capture_hooks_record_activations():
    cfg = ConformerConfig.tiny()
    enc = ConformerEncoder.from_config(cfg).eval()
    x, lengths = synth_batch(batch=2, time=20, dim=cfg.d_model)
    with capture(enc, include=("conv", "mhsa")) as acts:
        enc(x, lengths)
    assert any("conv" in k for k in acts)
    assert any("mhsa" in k for k in acts)


def test_ace_no_subsample_preserves_time():
    cfg = ConformerConfig.tiny()
    model = ConformerACE(cfg, n_mels=80, subsample=False).eval()
    x, lengths = synth_logmel(batch=2, time=64, n_mels=80)
    logits = model(x, lengths)
    assert logits.shape == (2, 64, len(MAJMIN_VOCAB))


def test_ace_subsample_quarters_time():
    cfg = ConformerConfig.tiny()
    model = ConformerACE(cfg, n_mels=80, subsample=True).eval()
    x, lengths = synth_logmel(batch=2, time=64, n_mels=80)
    logits = model(x, lengths)
    assert logits.shape == (2, 16, len(MAJMIN_VOCAB))  # 64 / 4
