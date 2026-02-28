"""
SummarizationGAN – orchestrates Generator + Discriminator losses.

Provides helpers for each training phase:
  1. Generator pre-training (cross-entropy)
  2. Discriminator pre-training (binary classification)
  3. Adversarial training (combined objective)
  4. RL fine-tuning (policy gradient with ROUGE reward)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from rouge_score import rouge_scorer

from .generator import Generator
from .discriminator import Discriminator


class SummarizationGAN(nn.Module):
    """Combined GAN wrapper for text summarization."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.generator = Generator(config)
        self.discriminator = Discriminator(config)

        # ROUGE scorer for RL rewards
        self._rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # ─────────────────────────────────────────────────────────────
    # Phase 1: Pre-train Generator (teacher forcing)
    # ─────────────────────────────────────────────────────────────
    def generator_pretrain_step(
        self,
        input_ids,
        attention_mask,
        labels,
        sampling_ratio: float = 0.0,
    ):
        """
        One pre-training step for the generator.

        If ``sampling_ratio > 0`` scheduled sampling is used; otherwise
        plain teacher forcing via the HuggingFace forward pass.
        """
        if sampling_ratio > 0:
            loss, logits = self.generator.forward_scheduled_sampling(
                input_ids, attention_mask, labels, sampling_ratio
            )
        else:
            outputs = self.generator(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            logits = outputs.logits

        return {"loss": loss, "logits": logits}

    # ─────────────────────────────────────────────────────────────
    # Phase 2: Pre-train Discriminator
    # ─────────────────────────────────────────────────────────────
    def discriminator_pretrain_step(
        self,
        real_input_ids,
        real_attention_mask,
        fake_input_ids,
        fake_attention_mask,
    ):
        """
        One step to train the discriminator on real vs. generated pairs.

        Inputs are already tokenised by ``Discriminator.prepare_input``.
        """
        real_logits = self.discriminator(real_input_ids, real_attention_mask)
        fake_logits = self.discriminator(fake_input_ids, fake_attention_mask)

        real_labels = torch.ones_like(real_logits)
        fake_labels = torch.zeros_like(fake_logits)

        loss_real = F.binary_cross_entropy_with_logits(real_logits, real_labels)
        loss_fake = F.binary_cross_entropy_with_logits(fake_logits, fake_labels)
        loss = (loss_real + loss_fake) / 2

        # Accuracy
        with torch.no_grad():
            preds = torch.cat([real_logits, fake_logits]).sigmoid() > 0.5
            targets = torch.cat(
                [real_labels, fake_labels]
            ).bool()
            acc = (preds.squeeze() == targets.squeeze()).float().mean()

        return {"loss": loss, "accuracy": acc}

    # ─────────────────────────────────────────────────────────────
    # Phase 3: Adversarial Training
    # ─────────────────────────────────────────────────────────────
    def adversarial_generator_step(
        self,
        input_ids,
        attention_mask,
        labels,
        articles_text,
    ):
        """
        Generator step during adversarial training.

        L_G = L_CE  +  λ · L_adv
        where L_adv = − log D(x, G(x))   (fool the discriminator)
        """
        # Cross-entropy component
        outputs = self.generator(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        ce_loss = outputs.loss

        # Generate summaries
        with torch.no_grad():
            gen_ids = self.generator.generate(input_ids, attention_mask).sequences
        gen_texts = self.generator.decode(gen_ids)

        # Adversarial component
        disc_inputs = self.discriminator.prepare_input(articles_text, gen_texts)
        fake_logits = self.discriminator(
            disc_inputs["input_ids"], disc_inputs["attention_mask"]
        )
        # Generator wants D to output 1 (real)
        adv_loss = F.binary_cross_entropy_with_logits(
            fake_logits, torch.ones_like(fake_logits)
        )

        total_loss = ce_loss + self.config.adv_lambda * adv_loss

        return {
            "loss": total_loss,
            "ce_loss": ce_loss.item(),
            "adv_loss": adv_loss.item(),
        }

    def adversarial_discriminator_step(
        self,
        input_ids,
        attention_mask,
        labels,
        articles_text,
        summaries_text,
    ):
        """
        Discriminator step during adversarial training.
        Classify real summaries as 1, generated summaries as 0.
        """
        # Generate fake summaries
        with torch.no_grad():
            gen_ids = self.generator.generate(input_ids, attention_mask).sequences
        gen_texts = self.generator.decode(gen_ids)

        # Real pairs
        real_inputs = self.discriminator.prepare_input(articles_text, summaries_text)
        real_logits = self.discriminator(
            real_inputs["input_ids"], real_inputs["attention_mask"]
        )

        # Fake pairs
        fake_inputs = self.discriminator.prepare_input(articles_text, gen_texts)
        fake_logits = self.discriminator(
            fake_inputs["input_ids"], fake_inputs["attention_mask"]
        )

        loss_real = F.binary_cross_entropy_with_logits(
            real_logits, torch.ones_like(real_logits)
        )
        loss_fake = F.binary_cross_entropy_with_logits(
            fake_logits, torch.zeros_like(fake_logits)
        )
        loss = (loss_real + loss_fake) / 2

        return {"loss": loss}

    # ─────────────────────────────────────────────────────────────
    # Phase 4: RL Fine-tuning (REINFORCE with ROUGE reward)
    # ─────────────────────────────────────────────────────────────
    def rl_step(
        self,
        input_ids,
        attention_mask,
        reference_texts,
    ):
        """
        Policy-gradient optimisation step.

        1. Sample summaries from the generator.
        2. Compute ROUGE-L reward for each sample.
        3. Optionally subtract a greedy baseline.
        4. L_RL = − Σ reward · log P(token)
        """
        # Sample from policy
        sample_ids, sample_log_probs = self.generator.sample(
            input_ids, attention_mask
        )
        sample_texts = self.generator.decode(sample_ids)

        # Greedy baseline
        if self.config.rl_baseline == "greedy":
            with torch.no_grad():
                greedy_ids = self.generator.generate(input_ids, attention_mask).sequences
            greedy_texts = self.generator.decode(greedy_ids)

        # Compute rewards
        rewards = []
        baselines = []
        for i, (sample_txt, ref_txt) in enumerate(
            zip(sample_texts, reference_texts)
        ):
            score = self._rouge.score(ref_txt, sample_txt)
            reward = score["rougeL"].fmeasure
            rewards.append(reward)

            if self.config.rl_baseline == "greedy":
                baseline_score = self._rouge.score(ref_txt, greedy_texts[i])
                baselines.append(baseline_score["rougeL"].fmeasure)

        rewards_t = torch.tensor(rewards, device=input_ids.device)
        if baselines:
            baselines_t = torch.tensor(baselines, device=input_ids.device)
            advantages = (rewards_t - baselines_t) * self.config.rl_reward_scale
        else:
            advantages = rewards_t * self.config.rl_reward_scale

        # Policy gradient loss: − reward * log prob  (averaged)
        # Mask padding in log_probs
        mask = (sample_ids != self.generator.tokenizer.pad_token_id).float()
        masked_log_probs = (sample_log_probs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        rl_loss = -(advantages.detach() * masked_log_probs).mean()

        return {
            "loss": rl_loss,
            "mean_reward": rewards_t.mean().item(),
            "mean_advantage": advantages.mean().item(),
        }
