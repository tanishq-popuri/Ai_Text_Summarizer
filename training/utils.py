"""
Training utilities – seed, device, checkpointing, LR scheduling.
"""

import os
import random
import logging

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config):
    """Return the torch device from config."""
    device = torch.device(config.device)
    logger.info("Using device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
    return device


# ── Checkpoint helpers ─────────────────────────────────────────────
def save_checkpoint(state: dict, filepath: str):
    """Save a training checkpoint."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    torch.save(state, filepath)
    logger.info("Checkpoint saved → %s", filepath)


def load_checkpoint(filepath: str, map_location="cpu"):
    """Load a training checkpoint."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"No checkpoint at {filepath}")
    state = torch.load(filepath, map_location=map_location, weights_only=False)
    logger.info("Checkpoint loaded ← %s", filepath)
    return state


# ── Early stopping ─────────────────────────────────────────────────
class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 3, mode: str = "max"):
        self.patience = patience
        self.mode = mode
        self.best = None
        self.counter = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        if self.best is None:
            self.best = value
            return False

        improved = (
            value > self.best if self.mode == "max" else value < self.best
        )
        if improved:
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info("Early stopping triggered (patience=%d)", self.patience)
        return self.should_stop


# ── Learning-rate scheduling helper ────────────────────────────────
def get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    """Linearly increase LR during warmup, then linearly decay."""
    from torch.optim.lr_scheduler import LambdaLR

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step)
            / float(max(1, total_steps - warmup_steps)),
        )

    return LambdaLR(optimizer, lr_lambda)
