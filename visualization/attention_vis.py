"""
Attention visualization utilities.

Extracts encoder-decoder cross-attention weights from BART/T5 and
plots them as heatmaps using matplotlib / seaborn.
"""

import os
import logging
from typing import Optional

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

logging.getLogger("matplotlib").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def extract_cross_attention(model_output):
    """
    Extract cross-attention weights from a HuggingFace generate output.

    Parameters
    ----------
    model_output : GenerateOutput with output_attentions=True

    Returns
    -------
    np.ndarray of shape (num_layers, num_heads, tgt_len, src_len)
    or None if not available.
    """
    cross_attentions = getattr(model_output, "cross_attentions", None)
    if cross_attentions is None:
        logger.warning("No cross-attention weights in model output.")
        return None

    # cross_attentions is a tuple of (layers,) each (B, heads, tgt_step, src_len)
    # For beam search the shape may differ; take first beam / batch element
    layers = []
    for layer_attn in cross_attentions:
        if isinstance(layer_attn, tuple):
            # Generated outputs are nested per step
            layer_attn = layer_attn[0]
        attn = layer_attn[0].detach().cpu().numpy()  # first batch element
        layers.append(attn)

    return np.array(layers)  # (L, H, T, S) or similar


def plot_attention_heatmap(
    attention: np.ndarray,
    source_tokens: list,
    target_tokens: list,
    layer: int = -1,
    head: Optional[int] = None,
    save_path: Optional[str] = None,
    title: str = "Cross-Attention",
    figsize: tuple = (12, 8),
):
    """
    Plot a single attention heatmap.

    Parameters
    ----------
    attention : (num_layers, num_heads, tgt_len, src_len)
    source_tokens : list of source token strings
    target_tokens : list of target token strings
    layer : which layer to visualise (default: last)
    head : which head (None = average over heads)
    save_path : file path to save figure
    """
    attn = attention[layer]  # (H, T, S)

    if head is not None:
        attn = attn[head]  # (T, S)
    else:
        attn = attn.mean(axis=0)  # average over heads → (T, S)

    # Trim to actual token lengths
    tgt_len = min(attn.shape[0], len(target_tokens))
    src_len = min(attn.shape[1], len(source_tokens))
    attn = attn[:tgt_len, :src_len]

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        attn,
        xticklabels=source_tokens[:src_len],
        yticklabels=target_tokens[:tgt_len],
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "Attention Weight"},
    )
    ax.set_xlabel("Source Tokens")
    ax.set_ylabel("Target Tokens")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=7)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Attention heatmap saved → %s", save_path)

    plt.close(fig)
    return fig


def visualize_attention(
    generator,
    text: str,
    config,
    save_dir: Optional[str] = None,
    max_source_tokens: int = 60,
    max_target_tokens: int = 40,
):
    """
    End-to-end: tokenise, generate with attention, and plot heatmaps.

    Saves one heatmap per layer to ``save_dir``.
    """
    save_dir = save_dir or config.attention_dir
    tokenizer = generator.tokenizer
    device = next(generator.parameters()).device

    inputs = tokenizer(
        text,
        max_length=config.max_source_length,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    generator.eval()
    with torch.no_grad():
        output = generator.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

    # Decode tokens for axis labels
    source_tokens = tokenizer.convert_ids_to_tokens(
        inputs["input_ids"][0][:max_source_tokens]
    )
    target_ids = output.sequences[0]
    target_tokens = tokenizer.convert_ids_to_tokens(
        target_ids[:max_target_tokens]
    )

    # Extract attention
    cross_attn = extract_cross_attention(output)
    if cross_attn is None:
        logger.warning("Could not extract attention – skipping visualisation.")
        return

    num_layers = cross_attn.shape[0]
    figs = []
    for layer_idx in range(num_layers):
        fig = plot_attention_heatmap(
            cross_attn,
            source_tokens,
            target_tokens,
            layer=layer_idx,
            save_path=os.path.join(save_dir, f"attention_layer_{layer_idx}.png"),
            title=f"Cross-Attention – Layer {layer_idx}",
        )
        figs.append(fig)

    # Also save head-averaged last-layer
    plot_attention_heatmap(
        cross_attn,
        source_tokens,
        target_tokens,
        layer=-1,
        save_path=os.path.join(save_dir, "attention_avg_last_layer.png"),
        title="Cross-Attention – Avg over heads (last layer)",
    )

    logger.info("Attention visualisations saved to %s", save_dir)
    return figs
