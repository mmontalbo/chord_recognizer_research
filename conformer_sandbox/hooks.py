"""Forward-hook helpers for visualizing what happens inside the encoder.

``capture`` registers forward hooks on chosen submodules and records their output
tensors, so a notebook can plot intermediate feature maps (time x channel) after a
single forward pass — no model surgery required.

    with capture(encoder, include=("conv", "mhsa")) as acts:
        encoder(x, lengths)
    acts["layers.0.conv"]   # tensor saved from that module's output
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable

import torch
from torch import nn


@contextmanager
def capture(model: nn.Module, include: Iterable[str] = ()):
    """Capture outputs of submodules whose qualified name contains any ``include`` substring.

    Yields a dict {module_name: output_tensor} populated after the forward pass.
    If ``include`` is empty, captures every leaf module.
    """
    include = tuple(include)
    saved: dict[str, torch.Tensor] = {}
    handles = []

    def make_hook(name: str):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            if isinstance(out, torch.Tensor):
                saved[name] = out.detach()
        return hook

    for name, module in model.named_modules():
        if name == "":
            continue
        is_leaf = next(module.children(), None) is None
        wanted = (not include) or any(s in name for s in include)
        if wanted and (include or is_leaf):
            handles.append(module.register_forward_hook(make_hook(name)))

    try:
        yield saved
    finally:
        for h in handles:
            h.remove()
