import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        r"""
        # 02 · Looking inside: attention, conv kernels, activations

        Same encoder as notebook 01, now *instrumented*. Move the sliders to inspect
        different blocks/heads — marimo re-runs the plots reactively.

        - **Attention maps** show which frames each query frame attends to (global mixing).
        - **Depthwise conv kernels** are the *local* temporal filters — one per channel.
        - **Activations** (via forward hooks) show the feature map after a chosen module.
        """
    )
    return


@app.cell
def _():
    import matplotlib.pyplot as plt
    import torch

    from conformer_sandbox import ConformerConfig, ConformerEncoder, synth_batch
    from conformer_sandbox.hooks import capture
    return (
        ConformerConfig,
        ConformerEncoder,
        capture,
        plt,
        synth_batch,
        torch,
    )


@app.cell
def _(ConformerConfig, ConformerEncoder, synth_batch, torch):
    cfg = ConformerConfig(d_model=144, num_heads=4, ffn_dim=576, num_layers=4, dropout=0.0)
    enc = ConformerEncoder.from_config(cfg).eval()
    x, lengths = synth_batch(batch=1, time=60, dim=cfg.d_model, seed=3)
    with torch.no_grad():
        enc(x, lengths, return_attn=True)
    attn_maps = enc.attention_maps()  # list of (B, heads, T, T), one per layer
    return attn_maps, cfg, enc, lengths, x


@app.cell
def _(cfg, mo):
    layer_idx = mo.ui.slider(0, cfg.num_layers - 1, value=0, label="block / layer")
    head_idx = mo.ui.slider(0, cfg.num_heads - 1, value=0, label="attention head")
    mo.hstack([layer_idx, head_idx], justify="start")
    return head_idx, layer_idx


@app.cell
def _(attn_maps, head_idx, layer_idx, plt):
    attn = attn_maps[layer_idx.value][0, head_idx.value].numpy()  # (T, T)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(attn, aspect="auto", origin="upper", cmap="magma")
    ax.set_title(f"Attention — layer {layer_idx.value}, head {head_idx.value}")
    ax.set_xlabel("key frame (attended to)")
    ax.set_ylabel("query frame")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig
    return attn, ax, fig, im


@app.cell
def _(enc, layer_idx, plt):
    # Depthwise conv weight: (channels, 1, kernel) -> (channels, kernel)
    kernels = enc.layers[layer_idx.value].conv.depthwise.weight.detach().squeeze(1).numpy()
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    im2 = ax2.imshow(kernels, aspect="auto", origin="lower", cmap="coolwarm")
    ax2.set_title(f"Depthwise conv kernels — layer {layer_idx.value}  (channel × tap)")
    ax2.set_xlabel("kernel tap (time offset)")
    ax2.set_ylabel("channel")
    fig2.colorbar(im2, ax=ax2, shrink=0.8)
    fig2
    return ax2, fig2, im2, kernels


@app.cell
def _(capture, enc, layer_idx, plt, x):
    # Activations after the convolution module of the selected layer (B, T, d).
    name = f"layers.{layer_idx.value}.conv"
    with capture(enc, include=(name,)) as acts:
        enc(x)
    feat = acts[name][0].numpy().T  # (d, T)
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    im3 = ax3.imshow(feat, aspect="auto", origin="lower", cmap="viridis")
    ax3.set_title(f"Activations after {name}  (channel × time)")
    ax3.set_xlabel("time frame")
    ax3.set_ylabel("channel")
    fig3.colorbar(im3, ax=ax3, shrink=0.8)
    fig3
    return acts, ax3, feat, fig3, im3, name


@app.cell
def _(mo):
    mo.md(
        r"""
        ### What to notice
        - Early layers often attend **locally** (a band near the diagonal); deeper layers
          spread out — global context accumulates with depth.
        - Each depthwise channel learns its own short temporal filter; together with
          attention, that's the Conformer's local+global split.
        - These are **random weights** (untrained), so patterns reflect initialization,
          not learned structure — but the *machinery* for inspecting a trained model is
          exactly this.

        Next: **03_toward_ace** — feed a real spectrogram through an encoder + chord head.
        """
    )
    return


if __name__ == "__main__":
    app.run()
