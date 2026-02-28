"""
Discriminator module for GAN-based abstractive text summarization.

A binary classifier that learns to distinguish human-written reference
summaries from generator-produced summaries, conditioned on the source
article.  Built on top of a pre-trained RoBERTa encoder.
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class Discriminator(nn.Module):
    """
    Discriminator that scores (article, summary) pairs.

    Architecture
    ─────────────
    1.  Concatenate ``[CLS] article [SEP] summary [SEP]``
    2.  Encode through RoBERTa
    3.  Take the ``[CLS]`` hidden state → MLP → sigmoid → P(real)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # ── Backbone ───────────────────────────────────────────────
        self.encoder = AutoModel.from_pretrained(config.discriminator_name)
        self.tokenizer = AutoTokenizer.from_pretrained(config.discriminator_name)
        hidden = config.discriminator_hidden_size

        # ── Classification head ────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, 1),   # single logit (real vs fake)
        )

    # ── Forward (token IDs already prepared) ───────────────────────
    def forward(self, input_ids, attention_mask=None):
        """
        Parameters
        ----------
        input_ids : (B, L)  –  tokenised ``article [SEP] summary``
        attention_mask : (B, L)

        Returns
        -------
        logits : (B, 1)  – raw logits; apply sigmoid for probabilities.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        cls_hidden = outputs.last_hidden_state[:, 0, :]   # [CLS]
        logits = self.classifier(cls_hidden)
        return logits

    # ── Convenience: tokenise article + summary pair ───────────────
    def prepare_input(self, articles, summaries, max_length=512):
        """
        Tokenise a batch of (article, summary) pairs for the discriminator.

        Returns dict with ``input_ids`` and ``attention_mask``
        tensors moved to the correct device.
        """
        # RoBERTa's tokenizer handles the SEP between sentence-pair inputs
        encoded = self.tokenizer(
            articles,
            summaries,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        device = next(self.parameters()).device
        return {k: v.to(device) for k, v in encoded.items()}

    # ── Prediction helper ──────────────────────────────────────────
    @torch.no_grad()
    def predict_proba(self, articles, summaries, max_length=512):
        """Return P(real) ∈ [0, 1] for each (article, summary) pair."""
        inputs = self.prepare_input(articles, summaries, max_length)
        logits = self.forward(inputs["input_ids"], inputs["attention_mask"])
        return torch.sigmoid(logits).squeeze(-1)
