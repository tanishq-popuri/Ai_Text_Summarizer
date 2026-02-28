"""
Data pipeline for loading and tokenising summarization datasets.

Supports CNN/DailyMail, XSum, arXiv, and PubMed via HuggingFace Datasets.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from datasets import load_dataset

from data.preprocessing import clean_text


class SummarizationDataset(Dataset):
    """
    PyTorch Dataset wrapping a HuggingFace summarization split.

    Each item returns a dict with ``input_ids``, ``attention_mask``,
    ``labels``, and raw text fields for the discriminator / evaluation.
    """

    def __init__(self, config, split: str = "train", max_samples=None):
        self.config = config
        self.split = split
        self.tokenizer = AutoTokenizer.from_pretrained(config.generator_name)

        # ── Load HuggingFace dataset ──────────────────────────────
        if config.dataset_name == "scientific_papers":
            raw = load_dataset(
                config.dataset_name,
                config.dataset_config or "arxiv",
                split=split,
                trust_remote_code=True,
            )
        elif config.dataset_config:
            raw = load_dataset(
                config.dataset_name,
                config.dataset_config,
                split=split,
                trust_remote_code=True,
            )
        else:
            raw = load_dataset(
                config.dataset_name,
                split=split,
                trust_remote_code=True,
            )

        if max_samples is not None:
            raw = raw.select(range(min(max_samples, len(raw))))

        self.articles = [
            clean_text(row[config.article_column]) for row in raw
        ]
        self.summaries = [
            clean_text(row[config.summary_column]) for row in raw
        ]

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):
        article = self.articles[idx]
        summary = self.summaries[idx]

        # Tokenise source
        src = self.tokenizer(
            article,
            max_length=self.config.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        # Tokenise target
        tgt = self.tokenizer(
            summary,
            max_length=self.config.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = src["input_ids"].squeeze(0)
        attention_mask = src["attention_mask"].squeeze(0)
        labels = tgt["input_ids"].squeeze(0)
        # Replace padding token id with -100 so loss ignores them
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "article_text": article,
            "summary_text": summary,
        }


def get_dataloader(
    config,
    split: str = "train",
    max_samples=None,
    shuffle=None,
    batch_size=None,
):
    """
    Convenience factory for creating a DataLoader.

    Parameters
    ----------
    config : Config
    split  : "train" | "validation" | "test"
    max_samples : optional limit on dataset size
    shuffle : defaults to True for train, False otherwise
    batch_size : override config batch size
    """
    if max_samples is None:
        max_samples = {
            "train": config.max_train_samples,
            "validation": config.max_val_samples,
            "test": config.max_test_samples,
        }.get(split)

    ds = SummarizationDataset(config, split=split, max_samples=max_samples)
    if shuffle is None:
        shuffle = split == "train"
    if batch_size is None:
        batch_size = config.pretrain_gen_batch_size

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
