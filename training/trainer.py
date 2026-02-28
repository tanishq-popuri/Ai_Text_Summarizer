"""
GANTrainer – full training orchestration for the GAN summarizer.

Training phases
───────────────
1. Pre-train Generator  (teacher forcing + scheduled sampling)
2. Pre-train Discriminator (real vs fake classification)
3. Adversarial Training  (alternate G/D updates)
4. RL Fine-tuning       (policy gradient with ROUGE reward)

Features: mixed-precision, gradient accumulation, TensorBoard logging,
checkpointing, early stopping.
"""

import os
import logging
import time
from typing import Optional

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from models.gan import SummarizationGAN
from data.dataset import get_dataloader
from evaluation.metrics import compute_rouge
from training.utils import (
    set_seed,
    get_device,
    save_checkpoint,
    load_checkpoint,
    EarlyStopping,
    get_linear_schedule_with_warmup,
)

logger = logging.getLogger(__name__)


class GANTrainer:
    """End-to-end trainer for the GAN summarization system."""

    def __init__(self, config):
        self.config = config
        set_seed(config.seed)
        self.device = get_device(config)

        # ── Model ──────────────────────────────────────────────────
        self.gan = SummarizationGAN(config).to(self.device)

        # ── TensorBoard ───────────────────────────────────────────
        self.writer = SummaryWriter(log_dir=config.log_dir)
        self.global_step = 0

        # ── Mixed precision ────────────────────────────────────────
        self.scaler = GradScaler(enabled=config.fp16 and self.device.type == "cuda")

    # ================================================================
    #  Phase 1: Pre-train Generator
    # ================================================================
    def pretrain_generator(self):
        logger.info("═══ Phase 1: Pre-training Generator ═══")

        optimizer = torch.optim.AdamW(
            self.gan.generator.parameters(),
            lr=self.config.pretrain_gen_lr,
        )
        train_loader = get_dataloader(self.config, "train")
        val_loader = get_dataloader(self.config, "validation", batch_size=self.config.pretrain_gen_batch_size)

        total_steps = (
            len(train_loader)
            // self.config.pretrain_gen_grad_accum
            * self.config.pretrain_gen_epochs
        )
        scheduler = get_linear_schedule_with_warmup(
            optimizer, self.config.pretrain_gen_warmup_steps, total_steps
        )
        early_stop = EarlyStopping(
            patience=self.config.early_stopping_patience, mode="max"
        )

        best_rouge = 0.0
        for epoch in range(1, self.config.pretrain_gen_epochs + 1):
            self.gan.generator.train()
            epoch_loss = 0.0

            # Scheduled sampling ratio
            ss_ratio = 0.0
            if self.config.scheduled_sampling:
                progress = epoch / max(self.config.pretrain_gen_epochs, 1)
                ss_ratio = (
                    self.config.ss_start_ratio
                    + (self.config.ss_end_ratio - self.config.ss_start_ratio)
                    * progress
                )

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                with autocast(enabled=self.config.fp16 and self.device.type == "cuda"):
                    result = self.gan.generator_pretrain_step(
                        input_ids, attention_mask, labels, ss_ratio
                    )
                    loss = result["loss"] / self.config.pretrain_gen_grad_accum

                self.scaler.scale(loss).backward()

                if (step + 1) % self.config.pretrain_gen_grad_accum == 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.gan.generator.parameters(),
                        self.config.pretrain_gen_max_grad_norm,
                    )
                    self.scaler.step(optimizer)
                    self.scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()
                    self.global_step += 1

                epoch_loss += result["loss"].item()

                if self.global_step % 100 == 0:
                    self.writer.add_scalar(
                        "pretrain_gen/loss", result["loss"].item(), self.global_step
                    )
                    self.writer.add_scalar(
                        "pretrain_gen/lr",
                        scheduler.get_last_lr()[0],
                        self.global_step,
                    )

            avg_loss = epoch_loss / max(len(train_loader), 1)
            logger.info(
                "Epoch %d/%d  loss=%.4f  ss_ratio=%.3f",
                epoch,
                self.config.pretrain_gen_epochs,
                avg_loss,
                ss_ratio,
            )

            # ── Validation ─────────────────────────────────────────
            val_rouge = self._validate(val_loader)
            self.writer.add_scalar("pretrain_gen/val_rougeL", val_rouge, epoch)
            logger.info("  val ROUGE-L = %.4f", val_rouge)

            if val_rouge > best_rouge:
                best_rouge = val_rouge
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "generator_state": self.gan.generator.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "rouge_l": val_rouge,
                    },
                    os.path.join(
                        self.config.checkpoint_dir, "generator_pretrain_best.pt"
                    ),
                )

            if early_stop.step(val_rouge):
                logger.info("Early stopping at epoch %d", epoch)
                break

    # ================================================================
    #  Phase 2: Pre-train Discriminator
    # ================================================================
    def pretrain_discriminator(self):
        logger.info("═══ Phase 2: Pre-training Discriminator ═══")

        optimizer = torch.optim.AdamW(
            self.gan.discriminator.parameters(),
            lr=self.config.pretrain_disc_lr,
        )
        train_loader = get_dataloader(
            self.config, "train", batch_size=self.config.pretrain_disc_batch_size
        )

        self.gan.generator.eval()  # freeze generator

        for epoch in range(1, self.config.pretrain_disc_epochs + 1):
            self.gan.discriminator.train()
            epoch_loss = 0.0
            epoch_acc = 0.0

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                articles_text = batch["article_text"]
                summaries_text = batch["summary_text"]

                # Generate fake summaries
                with torch.no_grad():
                    gen_ids = self.gan.generator.generate(
                        input_ids, attention_mask
                    ).sequences
                fake_texts = self.gan.generator.decode(gen_ids)

                # Prepare discriminator inputs
                real_enc = self.gan.discriminator.prepare_input(
                    list(articles_text), list(summaries_text)
                )
                fake_enc = self.gan.discriminator.prepare_input(
                    list(articles_text), fake_texts
                )

                with autocast(enabled=self.config.fp16 and self.device.type == "cuda"):
                    result = self.gan.discriminator_pretrain_step(
                        real_enc["input_ids"],
                        real_enc["attention_mask"],
                        fake_enc["input_ids"],
                        fake_enc["attention_mask"],
                    )

                loss = result["loss"]
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                epoch_acc += result["accuracy"].item()

            n = max(len(train_loader), 1)
            logger.info(
                "Disc Epoch %d/%d  loss=%.4f  acc=%.4f",
                epoch,
                self.config.pretrain_disc_epochs,
                epoch_loss / n,
                epoch_acc / n,
            )

        save_checkpoint(
            {"discriminator_state": self.gan.discriminator.state_dict()},
            os.path.join(self.config.checkpoint_dir, "discriminator_pretrain.pt"),
        )

    # ================================================================
    #  Phase 3: Adversarial Training
    # ================================================================
    def adversarial_training(self):
        logger.info("═══ Phase 3: Adversarial Training ═══")

        gen_optimizer = torch.optim.AdamW(
            self.gan.generator.parameters(), lr=self.config.adv_gen_lr
        )
        disc_optimizer = torch.optim.AdamW(
            self.gan.discriminator.parameters(), lr=self.config.adv_disc_lr
        )
        train_loader = get_dataloader(
            self.config, "train", batch_size=self.config.adv_batch_size
        )
        val_loader = get_dataloader(
            self.config, "validation", batch_size=self.config.adv_batch_size
        )
        early_stop = EarlyStopping(
            patience=self.config.early_stopping_patience, mode="max"
        )
        best_rouge = 0.0

        for epoch in range(1, self.config.adv_epochs + 1):
            self.gan.train()
            g_loss_total, d_loss_total = 0.0, 0.0

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                articles_text = list(batch["article_text"])
                summaries_text = list(batch["summary_text"])

                # ── Update Discriminator ───────────────────────────
                for _ in range(self.config.adv_disc_steps):
                    disc_optimizer.zero_grad()
                    with autocast(enabled=self.config.fp16 and self.device.type == "cuda"):
                        d_result = self.gan.adversarial_discriminator_step(
                            input_ids, attention_mask, labels,
                            articles_text, summaries_text,
                        )
                    self.scaler.scale(d_result["loss"]).backward()
                    self.scaler.step(disc_optimizer)
                    self.scaler.update()

                # ── Update Generator ───────────────────────────────
                gen_optimizer.zero_grad()
                with autocast(enabled=self.config.fp16 and self.device.type == "cuda"):
                    g_result = self.gan.adversarial_generator_step(
                        input_ids, attention_mask, labels, articles_text,
                    )
                self.scaler.scale(g_result["loss"]).backward()
                self.scaler.step(gen_optimizer)
                self.scaler.update()

                g_loss_total += g_result["loss"].item()
                d_loss_total += d_result["loss"].item()
                self.global_step += 1

                if self.global_step % 50 == 0:
                    self.writer.add_scalar(
                        "adv/g_loss", g_result["loss"].item(), self.global_step
                    )
                    self.writer.add_scalar(
                        "adv/d_loss", d_result["loss"].item(), self.global_step
                    )
                    self.writer.add_scalar(
                        "adv/ce_loss", g_result["ce_loss"], self.global_step
                    )
                    self.writer.add_scalar(
                        "adv/adv_loss", g_result["adv_loss"], self.global_step
                    )

            n = max(len(train_loader), 1)
            logger.info(
                "Adv Epoch %d/%d  G_loss=%.4f  D_loss=%.4f",
                epoch, self.config.adv_epochs,
                g_loss_total / n, d_loss_total / n,
            )

            val_rouge = self._validate(val_loader)
            self.writer.add_scalar("adv/val_rougeL", val_rouge, epoch)
            logger.info("  val ROUGE-L = %.4f", val_rouge)

            if val_rouge > best_rouge:
                best_rouge = val_rouge
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "generator_state": self.gan.generator.state_dict(),
                        "discriminator_state": self.gan.discriminator.state_dict(),
                    },
                    os.path.join(self.config.checkpoint_dir, "adversarial_best.pt"),
                )

            if early_stop.step(val_rouge):
                break

    # ================================================================
    #  Phase 4: RL Fine-tuning
    # ================================================================
    def rl_finetuning(self):
        logger.info("═══ Phase 4: RL Fine-tuning ═══")

        optimizer = torch.optim.AdamW(
            self.gan.generator.parameters(), lr=self.config.rl_lr
        )
        train_loader = get_dataloader(
            self.config, "train", batch_size=self.config.rl_batch_size
        )
        val_loader = get_dataloader(
            self.config, "validation", batch_size=self.config.rl_batch_size
        )
        best_rouge = 0.0

        for epoch in range(1, self.config.rl_epochs + 1):
            self.gan.generator.train()
            total_reward = 0.0

            for step, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                ref_texts = list(batch["summary_text"])

                optimizer.zero_grad()

                # RL step requires gradients on log-probs, so no autocast
                result = self.gan.rl_step(input_ids, attention_mask, ref_texts)
                result["loss"].backward()
                torch.nn.utils.clip_grad_norm_(
                    self.gan.generator.parameters(), 1.0
                )
                optimizer.step()

                total_reward += result["mean_reward"]
                self.global_step += 1

                if self.global_step % 50 == 0:
                    self.writer.add_scalar(
                        "rl/loss", result["loss"].item(), self.global_step
                    )
                    self.writer.add_scalar(
                        "rl/reward", result["mean_reward"], self.global_step
                    )

            n = max(len(train_loader), 1)
            logger.info(
                "RL Epoch %d/%d  avg_reward=%.4f",
                epoch, self.config.rl_epochs, total_reward / n,
            )

            val_rouge = self._validate(val_loader)
            self.writer.add_scalar("rl/val_rougeL", val_rouge, epoch)

            if val_rouge > best_rouge:
                best_rouge = val_rouge
                save_checkpoint(
                    {
                        "epoch": epoch,
                        "generator_state": self.gan.generator.state_dict(),
                        "rouge_l": val_rouge,
                    },
                    os.path.join(self.config.checkpoint_dir, "rl_best.pt"),
                )

    # ================================================================
    #  Full training pipeline
    # ================================================================
    def train(self):
        """Run all four training phases in sequence."""
        start = time.time()
        logger.info("Starting full GAN training pipeline")

        self.pretrain_generator()
        self.pretrain_discriminator()
        self.adversarial_training()
        self.rl_finetuning()

        elapsed = time.time() - start
        logger.info("Training complete in %.1f minutes", elapsed / 60)
        self.writer.close()

    # ================================================================
    #  Validation helper
    # ================================================================
    @torch.no_grad()
    def _validate(self, val_loader, max_batches: int = 50):
        """Compute ROUGE-L on a subset of validation data."""
        self.gan.generator.eval()
        preds, refs = [], []

        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            gen_ids = self.gan.generator.generate(
                input_ids, attention_mask
            ).sequences
            decoded = self.gan.generator.decode(gen_ids)
            preds.extend(decoded)
            refs.extend(batch["summary_text"])

        scores = compute_rouge(preds, refs)
        self.gan.generator.train()
        return scores["rougeL"]
