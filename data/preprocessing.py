"""
Text preprocessing utilities for the summarization pipeline.

Handles cleaning, normalisation, sentence segmentation, and dataset
statistics computation.
"""

import re
import logging

import nltk

# Ensure punkt tokenizer data is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

logger = logging.getLogger(__name__)


# ── Text cleaning ──────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Basic text normalisation:
    - Collapse whitespace
    - Remove control characters
    - Strip leading/trailing whitespace
    """
    if not text:
        return ""
    # Remove control chars except newlines
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse multiple spaces / newlines
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_summary(summary: str) -> str:
    """Extra normalisation useful for reference summaries (e.g. CNN/DM).

    CNN/DailyMail highlights are separated by newlines; join them.
    """
    summary = summary.replace("\n", " ").replace("  ", " ")
    return clean_text(summary)


# ── Sentence segmentation ─────────────────────────────────────────
def segment_sentences(text: str):
    """Split text into sentences using NLTK."""
    return nltk.sent_tokenize(text)


# ── Dataset statistics ─────────────────────────────────────────────
def get_dataset_stats(articles, summaries):
    """
    Compute basic statistics over a list of articles and summaries.

    Returns a dict with counts, mean / median / max lengths in words.
    """
    import numpy as np

    art_lens = [len(a.split()) for a in articles]
    sum_lens = [len(s.split()) for s in summaries]

    stats = {
        "num_samples": len(articles),
        "article_word_count": {
            "mean": float(np.mean(art_lens)),
            "median": float(np.median(art_lens)),
            "max": int(np.max(art_lens)),
            "min": int(np.min(art_lens)),
        },
        "summary_word_count": {
            "mean": float(np.mean(sum_lens)),
            "median": float(np.median(sum_lens)),
            "max": int(np.max(sum_lens)),
            "min": int(np.min(sum_lens)),
        },
        "compression_ratio_mean": float(
            np.mean([a / max(s, 1) for a, s in zip(art_lens, sum_lens)])
        ),
    }

    logger.info("Dataset stats: %s", stats)
    return stats
