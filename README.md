# conformer-sandbox

A small, readable, **from-scratch Conformer encoder** (Gulati et al. 2020,
[arXiv:2005.08100](https://arxiv.org/pdf/2005.08100)) built to be *inspected,
visualized, and modified* — aimed at **ACE** (automatic chord estimation).

The implementation deliberately mirrors `torchaudio.models.Conformer`, so weights
copy across and outputs match to floating-point tolerance (see `tests/test_parity.py`).
Attention currently uses **vanilla** `nn.MultiheadAttention`; swapping in
Transformer-XL **relative** positional encoding (as in the paper) is the intended
next "modify the model" exercise.

## Environment (Nix + uv)

Nix pins the interpreter + native libs; `uv` pins the Python packages.

```bash
nix develop            # enter dev shell (python 3.12, uv, ffmpeg, libsndfile, graphviz)
uv sync                # build .venv from pyproject.toml / uv.lock
uv run pytest          # parity + shape tests vs torchaudio
```

## Play with it (marimo notebooks)

```bash
uv run marimo edit notebooks/01_anatomy.py              # build/inspect the encoder, parity check
uv run marimo edit notebooks/02_attention_and_features.py  # attention maps, conv kernels, activations
uv run marimo edit notebooks/03_toward_ace.py           # spectrogram → encoder → per-frame chord head
```

## Layout

```
conformer_sandbox/
  config.py        ConformerConfig + S/M/L/tiny presets
  ffn.py           feed-forward module (macaron half-step)
  mhsa.py          vanilla multi-head self-attention (pre-norm)
  conv_module.py   pointwise→GLU→depthwise→BN→Swish→pointwise
  block.py         one Conformer block (macaron sandwich)
  encoder.py       stack of blocks (== torchaudio Conformer core)
  ace.py           ConvSubsampling + ConformerACE (chord head, 25-class maj/min)
  synth.py         synthetic inputs (no data setup needed)
  hooks.py         forward-hook activation capture for viz
  parity.py        weight-copy + comparison vs torchaudio
tests/             parity + shape tests
notebooks/         marimo notebooks (01–03)
```

## Status / next steps

- [x] Reproducible Nix+uv env (torch + MPS on Apple Silicon)
- [x] From-scratch encoder, numerically identical to torchaudio
- [x] Visualization notebooks (anatomy, internals, ACE plumbing)
- [ ] Relative positional encoding (paper-faithful attention)
- [ ] Real features (CQT/chroma, NNLS-Chroma) + datasets (Isophonics, Billboard)
- [ ] CRF/Viterbi decoding + `mir_eval` Weighted Chord Symbol Recall
