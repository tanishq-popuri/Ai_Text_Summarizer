"""
Evaluation metrics for abstractive text summarization.

Provides ROUGE (1, 2, L), BLEU, METEOR, and a combined helper.
"""

import logging
from typing import List, Dict

import nltk
from rouge_score import rouge_scorer

# Ensure NLTK data is available
for _pkg in ["punkt_tab", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{_pkg}" if "punkt" in _pkg else f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score as nltk_meteor

logger = logging.getLogger(__name__)


# ── ROUGE ──────────────────────────────────────────────────────────
def compute_rouge(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L F-measures averaged over the
    prediction/reference pairs.
    """
    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key] += result[key].fmeasure

    return {k: v / max(n, 1) for k, v in scores.items()}


# ── BLEU ───────────────────────────────────────────────────────────
def compute_bleu(
    predictions: List[str],
    references: List[str],
) -> float:
    """Compute corpus-level BLEU-4 with smoothing."""
    smooth = SmoothingFunction().method1
    total = 0.0
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        ref_tokens = ref.split()
        pred_tokens = pred.split()
        try:
            total += sentence_bleu(
                [ref_tokens], pred_tokens, smoothing_function=smooth
            )
        except Exception:
            total += 0.0

    return total / max(n, 1)


# ── METEOR ─────────────────────────────────────────────────────────
def compute_meteor(
    predictions: List[str],
    references: List[str],
) -> float:
    """Compute average METEOR score."""
    total = 0.0
    n = len(predictions)

    for pred, ref in zip(predictions, references):
        ref_tokens = nltk.word_tokenize(ref)
        pred_tokens = nltk.word_tokenize(pred)
        try:
            total += nltk_meteor([ref_tokens], pred_tokens)
        except Exception:
            total += 0.0

    return total / max(n, 1)


# ── Combined ───────────────────────────────────────────────────────
def compute_all_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute all automatic metrics in one call.

    Returns
    -------
    dict with keys: rouge1, rouge2, rougeL, bleu, meteor
    """
    rouge = compute_rouge(predictions, references)
    bleu = compute_bleu(predictions, references)
    meteor = compute_meteor(predictions, references)

    results = {
        **rouge,
        "bleu": bleu,
        "meteor": meteor,
    }
    logger.info("Evaluation results: %s", results)
    return results


# ── Human evaluation template ─────────────────────────────────────
HUMAN_EVAL_CRITERIA = """
Human Evaluation Criteria  (rate 1–5 each)
─────────────────────────────────────────
1. Fluency      : Is the summary grammatically correct and natural?
2. Coherence    : Does the summary form a logical, well-structured whole?
3. Faithfulness : Does the summary accurately reflect the source article?
4. Informativeness : Does the summary capture the key information?
5. Conciseness  : Is the summary free of unnecessary repetition / filler?
"""
