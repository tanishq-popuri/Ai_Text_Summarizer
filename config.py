"""
Central configuration for the GAN-based Text Summarization system.
All hyperparameters, model choices, and paths are defined here.
"""

from dataclasses import dataclass, field
from typing import Optional
import os
import torch


@dataclass
class Config:
    """Master configuration for the GAN summarization pipeline."""

    # ── Model Architecture ──────────────────────────────────────────────
    generator_name: str = "facebook/bart-base"
    discriminator_name: str = "roberta-base"
    generator_hidden_size: int = 768
    discriminator_hidden_size: int = 768
    discriminator_num_labels: int = 2  # real / fake

    # ── Dataset ─────────────────────────────────────────────────────────
    dataset_name: str = "cnn_dailymail"          # cnn_dailymail | xsum | scientific_papers
    dataset_config: Optional[str] = "3.0.0"      # config for CNN/DailyMail; None for XSum
    dataset_subset: Optional[str] = None         # "arxiv" or "pubmed" for scientific_papers
    max_source_length: int = 512
    max_target_length: int = 128
    max_train_samples: Optional[int] = None      # None = use all
    max_val_samples: Optional[int] = None
    max_test_samples: Optional[int] = None

    # Article / summary column names per dataset (auto-set in __post_init__)
    article_column: str = "article"
    summary_column: str = "highlights"

    # ── Training – General ──────────────────────────────────────────────
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 2
    fp16: bool = True                            # mixed-precision training

    # ── Training – Pre-train Generator ──────────────────────────────────
    pretrain_gen_epochs: int = 5
    pretrain_gen_lr: float = 3e-5
    pretrain_gen_batch_size: int = 8
    pretrain_gen_grad_accum: int = 4
    pretrain_gen_warmup_steps: int = 500
    pretrain_gen_max_grad_norm: float = 1.0

    # ── Training – Pre-train Discriminator ──────────────────────────────
    pretrain_disc_epochs: int = 3
    pretrain_disc_lr: float = 2e-5
    pretrain_disc_batch_size: int = 16

    # ── Training – Adversarial ──────────────────────────────────────────
    adv_epochs: int = 5
    adv_gen_lr: float = 1e-5
    adv_disc_lr: float = 1e-5
    adv_batch_size: int = 8
    adv_lambda: float = 0.1           # weight of adversarial loss
    adv_disc_steps: int = 1           # D updates per G update

    # ── Training – RL Fine-tuning ───────────────────────────────────────
    rl_epochs: int = 3
    rl_lr: float = 1e-5
    rl_batch_size: int = 8
    rl_reward_scale: float = 1.0      # scaling factor for ROUGE reward
    rl_baseline: str = "greedy"       # "greedy" or "moving_avg"

    # ── Scheduled Sampling ──────────────────────────────────────────────
    scheduled_sampling: bool = True
    ss_start_ratio: float = 0.0       # fraction of model-predicted tokens at start
    ss_end_ratio: float = 0.5         # fraction at end of pre-training
    ss_warmup_steps: int = 1000

    # ── Beam Search / Decoding ──────────────────────────────────────────
    num_beams: int = 4
    length_penalty: float = 2.0
    no_repeat_ngram_size: int = 3
    min_summary_length: int = 30
    max_summary_length: int = 142

    # ── Early Stopping ──────────────────────────────────────────────────
    early_stopping_patience: int = 3
    early_stopping_metric: str = "rouge_l"  # monitor metric

    # ── Paths ───────────────────────────────────────────────────────────
    output_dir: str = "outputs"
    checkpoint_dir: str = "outputs/checkpoints"
    log_dir: str = "outputs/logs"
    results_dir: str = "outputs/results"
    attention_dir: str = "outputs/attention_maps"

    def __post_init__(self):
        """Adjust column names for the chosen dataset and create dirs."""
        if self.dataset_name == "xsum":
            self.article_column = "document"
            self.summary_column = "summary"
            self.dataset_config = None
        elif self.dataset_name == "scientific_papers":
            self.article_column = "article"
            self.summary_column = "abstract"
            self.dataset_config = self.dataset_subset or "arxiv"
        # cnn_dailymail uses defaults: article / highlights

        for d in [self.output_dir, self.checkpoint_dir,
                  self.log_dir, self.results_dir, self.attention_dir]:
            os.makedirs(d, exist_ok=True)


# ── Quick helpers ───────────────────────────────────────────────────────
def get_config(**overrides) -> Config:
    """Return a Config with optional keyword overrides."""
    return Config(**overrides)
