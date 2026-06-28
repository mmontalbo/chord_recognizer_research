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
        # 03 · Toward ACE: spectrogram → encoder → per-frame chord head

        We synthesize a **C-major chord**, turn it into a log-mel spectrogram, and run it
        through `front-end → Conformer encoder → per-frame chord classifier`.

        ⚠️ The model is **untrained**, so predictions are meaningless — the point is the
        *plumbing*: confirming shapes line up end-to-end and that the encoder emits a
        per-frame chord posterior, the object a real ACE system would train and decode.
        """
    )
    return


@app.cell
def _():
    import librosa
    import numpy as np
    import torch

    from conformer_sandbox import ConformerConfig
    from conformer_sandbox.ace import MAJMIN_VOCAB, ConformerACE
    return ConformerACE, ConformerConfig, MAJMIN_VOCAB, librosa, np, torch


@app.cell
def _(librosa, mo, np):
    sr = 22050
    dur = 2.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    # C major triad: C4, E4, G4
    freqs = {"C4": 261.63, "E4": 329.63, "G4": 392.00}
    audio = sum(np.sin(2 * np.pi * f * t) for f in freqs.values()).astype(np.float32)
    audio /= np.max(np.abs(audio))

    n_mels = 80
    melspec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels)
    logmel = librosa.power_to_db(melspec, ref=np.max)  # (n_mels, frames)
    mo.md(
        f"Synthesized a C-major triad ({', '.join(freqs)}) → "
        f"log-mel spectrogram `{logmel.shape}` (n_mels × frames)."
    )
    return audio, dur, freqs, logmel, melspec, n_mels, sr, t


@app.cell
def _(ConformerACE, ConformerConfig, MAJMIN_VOCAB, logmel, np, torch):
    model = ConformerACE(ConformerConfig.tiny(), n_mels=logmel.shape[0], subsample=False).eval()
    x = torch.from_numpy(logmel.T).unsqueeze(0).float()  # (1, frames, n_mels)
    lengths = torch.tensor([logmel.shape[1]])
    with torch.no_grad():
        logits = model(x, lengths)  # (1, frames, 25)
    probs = logits.softmax(-1)[0].numpy()  # (frames, 25)
    pred = [MAJMIN_VOCAB[i] for i in logits[0].argmax(-1).numpy()]
    n_params = sum(p.numel() for p in model.parameters())
    return lengths, logits, model, n_params, pred, probs, x


@app.cell
def _(mo, n_params, pred, probs, x):
    mo.md(
        f"""
        End-to-end shapes: input `{tuple(x.shape)}` (batch, frames, n_mels) →
        chord logits `{tuple((probs.shape[0], probs.shape[1]))}` (frames, 25 classes).

        Full model params (front-end + encoder + head): **{n_params:,}**.

        Most-frequent (untrained) prediction across frames: **`{max(set(pred), key=pred.count)}`**
        — random, as expected.
        """
    )
    return


@app.cell
def _(MAJMIN_VOCAB, logmel, probs):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7), height_ratios=[1, 1.4])
    im1 = ax1.imshow(logmel, aspect="auto", origin="lower", cmap="magma")
    ax1.set_title("Input log-mel spectrogram (C-major triad)")
    ax1.set_xlabel("frame")
    ax1.set_ylabel("mel bin")
    fig.colorbar(im1, ax=ax1, shrink=0.8)

    im2 = ax2.imshow(probs.T, aspect="auto", origin="lower", cmap="viridis")
    ax2.set_title("Per-frame chord posterior (UNTRAINED — illustrates the output shape)")
    ax2.set_xlabel("frame")
    ax2.set_ylabel("chord class")
    ax2.set_yticks(range(len(MAJMIN_VOCAB)))
    ax2.set_yticklabels(MAJMIN_VOCAB, fontsize=6)
    fig.colorbar(im2, ax=ax2, shrink=0.8)
    fig.tight_layout()
    fig
    return ax1, ax2, fig, im1, im2, plt


@app.cell
def _(mo):
    mo.md(
        r"""
        ### What's next to make this a *real* ACE system
        1. **Features**: swap log-mel for CQT/chroma (pitch-aligned), or NNLS-Chroma.
        2. **Data**: train on annotated corpora — Isophonics/Beatles, McGill Billboard.
        3. **Decoding**: add a CRF / Viterbi layer for temporally smooth chord sequences
           (this is the "+CRF" in Korzeniowski & Widmer and in ChordFormer).
        4. **Evaluation**: score with `mir_eval` Weighted Chord Symbol Recall.
        5. **Rel-pos attention**: replace vanilla MHSA with Transformer-XL relative
           positional encoding to match arXiv:2005.08100 faithfully.
        """
    )
    return


if __name__ == "__main__":
    app.run()
