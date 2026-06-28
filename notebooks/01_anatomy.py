import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # 01 · Conformer encoder anatomy

    Goal: build a mental model of the **Conformer encoder**
    (Gulati et al. 2020, [arXiv:2005.08100](https://arxiv.org/pdf/2005.08100))
    by running it, reading its shapes, and confirming our from-scratch code is
    numerically identical to `torchaudio`'s reference.

    ### First: what is `x`?

    Audio becomes a **spectrogram** — a grid of "how much energy at each pitch,
    over time". We slice that into short **frames** (~tens of milliseconds each).
    Every frame is described by a list of numbers (a **vector**); here that list is
    `d_model = 144` numbers long.

    So `x` is a stack of vectors — shape **`(batch, time, d_model)`**:

    - **batch** = how many audio clips we process at once,
    - **time** = how many frames (time-slices),
    - **d_model** = the size of each frame's description vector.

    The encoder's whole job is to take that stack and return a *better* stack of the
    same shape — each frame's vector rewritten to capture musical context (later, a
    tiny classifier turns each improved frame-vector into a chord label).

    A Conformer **encoder** is just **N identical "blocks" stacked** in a row, each one
    refining `x` a little more. So the key thing to understand is **one block**.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### The pattern `x = x + something(x)` (a "residual" / skip connection)

    Read `x = x + FFN(x)` as: *"take x, compute something new from it, then **add** that
    back to the original instead of replacing it."*

    Why add instead of replace? Two reasons, both about making deep stacks trainable:

    1. **The original always has a clear path through.** Information can't get lost if a
       layer turns out unhelpful — worst case it adds ~nothing.
    2. **Each layer only has to learn a small *adjustment*** (the "residual"), not
       re-derive everything from scratch. Much easier to learn.

    Every line below is this same add-back pattern. Each `something(x)` is one of three
    kinds of transformation, described next.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### The three transformations

    **`FFN(x)` — feed-forward network (works on each frame *alone*).**
    A small 2-layer network applied to **every frame independently**. It re-mixes the
    144 numbers *within* a frame but cannot look at other frames. Intuition: *"polish
    each time-slice's description on its own."*

    **`MHSA(x)` — multi-head self-attention (the *global* mixer).**
    Lets **each frame look at every other frame** and pull in information from the
    relevant ones. "*Self*" = the sequence attends to itself; "*multi-head*" = it does
    this several times in parallel, each "head" free to focus on something different
    (one head might track the bass note, another the melody). This is how a frame gets
    **long-range context** — what happened elsewhere in the clip.

    **`Conv(x)` — depthwise convolution (the *local* mixer).**
    Slides a small window over **neighboring frames** and blends them — local, in-time
    mixing. "*Depthwise*" = each of the 144 channels gets its own tiny filter (cheap and
    focused). Intuition: *"smooth/sharpen using a few adjacent time-slices."* Chords last
    for a stretch of time, so blending neighbors is genuinely useful.

    **Why both attention *and* convolution?** Attention is great at *global* relationships
    but has no built-in sense of "nearby"; convolution is great at *local* detail and is
    efficient. The Conformer's whole idea is in its name — a **conv**olution-augmented
    trans**former** — use both in every block.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### The "macaron" sandwich (and the `0.5 *`)

    A French **macaron** is two cookie shells with a filling in the middle. A *standard*
    Transformer block puts **one** FFN *after* the attention. The Conformer instead puts
    **half an FFN before** the attention+conv core and **half an FFN after** — two
    "shells" (FFNs) bracketing the "filling" (attention + convolution). Empirically this
    sandwich trains to better accuracy.

    The **`0.5 *`** is literally the "half": each of the two FFNs contributes half as much,
    so together they're worth roughly one full FFN — just split to wrap around the core.

    Finally, **`LayerNorm(x)`** *normalizes*: it rescales each frame's vector to a steady
    range (so values don't blow up or shrink to nothing as `x` flows through many blocks).
    It's a stability/housekeeping step. (There are smaller LayerNorms inside each
    sub-module too; this final one tidies the block's output.)

    Putting it together — **one Conformer block**:

    ```
    x = x + 0.5 * FFN(x)     # 1. polish each frame on its own        (first shell)
    x = x +       MHSA(x)    # 2. let frames share GLOBAL context     (attention)
    x = x +       Conv(x)    # 3. blend with LOCAL neighbors          (convolution)
    x = x + 0.5 * FFN(x)     # 4. polish each frame again             (second shell)
    x = LayerNorm(x)         # 5. rescale for stability
    ```

    Stack `N` of these and each frame's 144-number description gets progressively richer
    in musical context — which is exactly what a chord classifier needs.
    """)
    return


@app.cell
def _():
    import torch
    from torchinfo import summary

    from conformer_sandbox import (
        ConformerBlock,
        ConformerConfig,
        ConformerEncoder,
        synth_batch,
    )

    return (
        ConformerBlock,
        ConformerConfig,
        ConformerEncoder,
        summary,
        synth_batch,
        torch,
    )


@app.cell
def _(ConformerConfig, ConformerEncoder, synth_batch):
    cfg = ConformerConfig.tiny()  # d_model=144, heads=4, ffn=576, 2 blocks
    enc = ConformerEncoder.from_config(cfg).eval()
    x, lengths = synth_batch(batch=2, time=50, dim=cfg.d_model, seed=0)
    cfg
    return cfg, enc, x


@app.cell
def _(mo, x):
    batch, time, d_model = x.shape
    one_clip = x[0]       # a single "song": (time, d_model) matrix
    one_frame = x[0, 0]   # a single frame: (d_model,) vector
    preview = ", ".join(f"{v:+.2f}" for v in one_frame[:8].tolist())
    mo.md(
        f"""
        ### The input shape, concretely

        `synth_batch(batch=2, time=50, dim={d_model})` produced a tensor `x`:

        | what it is | value |
        |---|---|
        | `x.shape` (the whole stack) | `{tuple(x.shape)}` → (batch, time, d_model) |
        | `batch` — how many clips | `{batch}` |
        | `time` — frames per clip | `{time}` |
        | `d_model` — numbers per frame | `{d_model}` |
        | total numbers (`batch×time×d_model`) | `{x.numel():,}` |

        Pulling pieces out by indexing the axes left-to-right:

        - `x[0]` → one clip → shape `{tuple(one_clip.shape)}`  (a `time × d_model` matrix — one "song")
        - `x[0, 0]` → one frame of that clip → shape `{tuple(one_frame.shape)}`  (a vector of {d_model} numbers)
        - `x[:1]` → batch-of-one → shape `{tuple(x[:1].shape)}`  (the same single clip, batch axis kept)

        The first 8 of the {d_model} numbers in frame `x[0, 0]`:

        ```
        [{preview}, ...]
        ```

        They're random here (synthetic input); in a real run each frame would hold
        spectrogram features for that ~20 ms slice of audio.
        """
    )
    return


@app.cell
def _(enc, mo, torch, x):
    with torch.no_grad():
        y, _ = enc(x)
    mo.md(
        f"""
        **Forward pass.** Input `{tuple(x.shape)}` → output `{tuple(y.shape)}`
        — the encoder preserves `(batch, time, d_model)`; it re-represents each
        frame, it does not change the sequence length.

        Encoder parameters: **{enc.num_parameters():,}** (block stack only).
        """
    )
    return


@app.cell
def _(enc, mo, summary, x):
    stats = summary(enc, input_data=(x,), depth=4, verbose=0)
    mo.md(f"### Layer-by-layer shapes (torchinfo)\n```\n{stats}\n```")
    return


@app.cell
def _(ConformerBlock, cfg, mo):
    block = ConformerBlock(
        cfg.d_model, cfg.num_heads, cfg.ffn_dim, cfg.conv_kernel_size
    )
    mo.md(
        "### One block's submodules\n"
        "Notice the four residual streams (ffn1 → mhsa → conv → ffn2 → final LN):\n"
        f"```\n{block}\n```"
    )
    return


@app.cell
def _(enc, mo, x):
    # torchview renders the computational graph (needs the Nix `graphviz` binary).
    try:
        from torchview import draw_graph

        g = draw_graph(
            enc, input_data=(x,), depth=2, expand_nested=False, graph_name="ConformerEncoder"
        )
        graph_view = g.visual_graph
    except Exception as e:  # keep the notebook runnable even if rendering fails
        graph_view = mo.md(f"*(torchview graph unavailable: {e})*")
    graph_view
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Parity with `torchaudio`

    Our modules mirror `torchaudio.models.Conformer`'s layer structure, so we
    can copy weights across and confirm identical output. This is the safety net
    that lets us trust later modifications.
    """)
    return


@app.cell
def _(ConformerConfig, ConformerEncoder, mo, synth_batch, torch):
    from conformer_sandbox.parity import build_reference, copy_encoder_from_torchaudio

    pcfg = ConformerConfig(d_model=144, num_heads=4, ffn_dim=576, num_layers=2, dropout=0.0)
    ref = build_reference(pcfg).eval()
    ours = ConformerEncoder.from_config(pcfg).eval()
    copy_encoder_from_torchaudio(ours, ref)

    px, plen = synth_batch(batch=3, time=40, dim=pcfg.d_model, seed=7)
    with torch.no_grad():
        a, _ = ours(px, plen)
        b, _ = ref(px, plen)
    max_diff = (a - b).abs().max().item()
    mo.md(
        f"Max abs difference vs torchaudio: **{max_diff:.2e}** "
        f"({'✅ identical' if max_diff < 1e-5 else '⚠️ check'})."
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Takeaways
    - The encoder is `N` identical blocks; each mixes **global** (attention) and
      **local** (depthwise conv) structure, wrapped by two half-FFNs.
    - It maps `(B, T, d)` → `(B, T, d)` — a per-frame re-representation.
    - Our code == torchaudio numerically, so the next notebooks can safely
      *look inside* (02) and *bolt on a chord head* (03).

    Next: **02_attention_and_features** — visualize attention maps, conv kernels,
    and intermediate activations.
    """)
    return


if __name__ == "__main__":
    app.run()
