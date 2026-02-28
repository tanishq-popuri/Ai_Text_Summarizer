"""
train.py – Entry-point for training the GAN summarization model.

Usage
─────
    python train.py                         # default config
    python train.py --dataset xsum          # XSum dataset
    python train.py --epochs 10 --lr 2e-5   # override hyper-params
"""

import argparse
import logging
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from training.trainer import GANTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-25s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train GAN Text Summarizer")

    # Dataset
    p.add_argument("--dataset", type=str, default="cnn_dailymail",
                    choices=["cnn_dailymail", "xsum", "scientific_papers"],
                    help="Dataset to train on")
    p.add_argument("--dataset_subset", type=str, default=None,
                    help="Subset for scientific_papers (arxiv / pubmed)")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_val_samples", type=int, default=None)

    # Model
    p.add_argument("--generator", type=str, default="facebook/bart-base")
    p.add_argument("--discriminator", type=str, default="roberta-base")

    # Training
    p.add_argument("--pretrain_epochs", type=int, default=None)
    p.add_argument("--adv_epochs", type=int, default=None)
    p.add_argument("--rl_epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no_fp16", action="store_false", dest="fp16")

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output_dir", type=str, default="outputs")

    # Phase selection (run subset of phases)
    p.add_argument("--phase", type=str, default="all",
                    choices=["all", "pretrain_gen", "pretrain_disc", "adversarial", "rl"],
                    help="Which training phase to run")

    return p.parse_args()


def main():
    args = parse_args()

    # Build config with CLI overrides
    overrides = {
        "dataset_name": args.dataset,
        "dataset_subset": args.dataset_subset,
        "generator_name": args.generator,
        "discriminator_name": args.discriminator,
        "seed": args.seed,
        "fp16": args.fp16,
        "output_dir": args.output_dir,
        "checkpoint_dir": os.path.join(args.output_dir, "checkpoints"),
        "log_dir": os.path.join(args.output_dir, "logs"),
        "results_dir": os.path.join(args.output_dir, "results"),
    }
    if args.max_train_samples:
        overrides["max_train_samples"] = args.max_train_samples
    if args.max_val_samples:
        overrides["max_val_samples"] = args.max_val_samples
    if args.pretrain_epochs:
        overrides["pretrain_gen_epochs"] = args.pretrain_epochs
    if args.adv_epochs:
        overrides["adv_epochs"] = args.adv_epochs
    if args.rl_epochs:
        overrides["rl_epochs"] = args.rl_epochs
    if args.lr:
        overrides["pretrain_gen_lr"] = args.lr
        overrides["adv_gen_lr"] = args.lr
    if args.batch_size:
        overrides["pretrain_gen_batch_size"] = args.batch_size
        overrides["adv_batch_size"] = args.batch_size
        overrides["rl_batch_size"] = args.batch_size

    config = Config(**overrides)

    logger.info("=" * 60)
    logger.info("  GAN Text Summarizer – Training")
    logger.info("=" * 60)
    logger.info("Dataset      : %s", config.dataset_name)
    logger.info("Generator    : %s", config.generator_name)
    logger.info("Discriminator: %s", config.discriminator_name)
    logger.info("Device       : %s", config.device)
    logger.info("FP16         : %s", config.fp16)
    logger.info("=" * 60)

    trainer = GANTrainer(config)

    if args.phase == "all":
        trainer.train()
    elif args.phase == "pretrain_gen":
        trainer.pretrain_generator()
    elif args.phase == "pretrain_disc":
        trainer.pretrain_discriminator()
    elif args.phase == "adversarial":
        trainer.adversarial_training()
    elif args.phase == "rl":
        trainer.rl_finetuning()

    logger.info("Done.")


if __name__ == "__main__":
    main()
