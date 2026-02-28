"""
Generator module for GAN-based abstractive text summarization.

Wraps a pre-trained Transformer encoder-decoder (BART / T5) and adds
support for scheduled sampling and policy-gradient sampling used during
adversarial and RL training phases.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    BartForConditionalGeneration,
    T5ForConditionalGeneration,
)


class Generator(nn.Module):
    """
    Transformer-based sequence-to-sequence generator for abstractive
    summarization.  Backed by BART (default) or T5.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model_name = config.generator_name

        # ── Load pre-trained backbone ──────────────────────────────
        if "t5" in self.model_name.lower():
            self.model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        else:
            self.model = BartForConditionalGeneration.from_pretrained(self.model_name)

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.vocab_size = self.model.config.vocab_size

    # ── Standard forward (teacher forcing) ─────────────────────────
    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None,
        decoder_input_ids=None,
    ):
        """
        Standard forward pass with teacher forcing.
        Returns model output including loss (if labels provided) and logits.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            decoder_input_ids=decoder_input_ids,
            output_attentions=True,
            output_hidden_states=True,
        )
        return outputs

    # ── Scheduled-sampling forward ─────────────────────────────────
    def forward_scheduled_sampling(
        self,
        input_ids,
        attention_mask,
        labels,
        sampling_ratio: float = 0.0,
    ):
        """
        Forward pass with scheduled sampling.

        At each decoder step the model uses either the ground-truth token
        (probability 1 − sampling_ratio) or its own previous prediction
        (probability sampling_ratio).
        """
        encoder_outputs = self.model.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask
        )

        batch_size, max_len = labels.shape
        device = input_ids.device

        # Decoder start token
        if hasattr(self.model.config, "decoder_start_token_id"):
            start_token_id = self.model.config.decoder_start_token_id
        else:
            start_token_id = self.tokenizer.bos_token_id or 0

        decoder_input = torch.full(
            (batch_size, 1), start_token_id, dtype=torch.long, device=device
        )

        all_logits = []
        for step in range(max_len):
            out = self.model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input,
                attention_mask=attention_mask,
            )
            step_logits = out.logits[:, -1, :]  # (B, V)
            all_logits.append(step_logits.unsqueeze(1))

            # Decide next input
            if step < max_len - 1:
                use_model = torch.rand(batch_size, device=device) < sampling_ratio
                model_token = step_logits.argmax(dim=-1)  # (B,)
                gt_token = labels[:, step]
                next_token = torch.where(use_model, model_token, gt_token).unsqueeze(1)
                decoder_input = torch.cat([decoder_input, next_token], dim=1)

        logits = torch.cat(all_logits, dim=1)  # (B, T, V)

        # Cross-entropy loss
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
        )
        return loss, logits

    # ── Policy-gradient sampling (RL / adversarial) ────────────────
    @torch.no_grad()
    def sample(
        self,
        input_ids,
        attention_mask=None,
        max_length=None,
        temperature: float = 1.0,
    ):
        """
        Sample token-by-token from the generator (no teacher forcing).
        Returns generated token IDs and per-step log-probabilities.
        """
        max_length = max_length or self.config.max_target_length
        device = input_ids.device
        batch_size = input_ids.size(0)

        encoder_outputs = self.model.get_encoder()(
            input_ids=input_ids, attention_mask=attention_mask
        )

        start_token_id = getattr(
            self.model.config, "decoder_start_token_id",
            self.tokenizer.bos_token_id or 0,
        )
        decoder_input = torch.full(
            (batch_size, 1), start_token_id, dtype=torch.long, device=device
        )

        eos_token_id = self.tokenizer.eos_token_id

        generated_ids = []
        log_probs = []

        for _ in range(max_length):
            out = self.model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=decoder_input,
                attention_mask=attention_mask,
            )
            next_logits = out.logits[:, -1, :] / temperature
            probs = F.softmax(next_logits, dim=-1)
            token = torch.multinomial(probs, 1)  # (B, 1)
            lp = torch.log(probs.gather(1, token) + 1e-12)

            generated_ids.append(token)
            log_probs.append(lp)

            decoder_input = torch.cat([decoder_input, token], dim=1)

            # Stop if all sequences produced EOS
            if eos_token_id is not None and (token.squeeze(-1) == eos_token_id).all():
                break

        generated_ids = torch.cat(generated_ids, dim=1)  # (B, T')
        log_probs = torch.cat(log_probs, dim=1)            # (B, T')
        return generated_ids, log_probs

    # ── Greedy / beam-search generation (inference) ────────────────
    def generate(
        self,
        input_ids,
        attention_mask=None,
        num_beams=None,
        length_penalty=None,
        no_repeat_ngram_size=None,
        min_length=None,
        max_length=None,
    ):
        """Wrapper around HuggingFace .generate() with project defaults."""
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=num_beams or self.config.num_beams,
            length_penalty=length_penalty or self.config.length_penalty,
            no_repeat_ngram_size=(
                no_repeat_ngram_size or self.config.no_repeat_ngram_size
            ),
            min_length=min_length or self.config.min_summary_length,
            max_length=max_length or self.config.max_summary_length,
            early_stopping=True,
            output_attentions=True,
            return_dict_in_generate=True,
        )

    # ── Convenience ────────────────────────────────────────────────
    def decode(self, token_ids):
        """Decode token IDs to text strings."""
        return self.tokenizer.batch_decode(token_ids, skip_special_tokens=True)
