"""
evaluate_model.py – Standalone evaluation of a trained summarization model.

Usage
─────
    python evaluate_model.py --checkpoint outputs/checkpoints/rl_best.pt
    python evaluate_model.py --checkpoint outputs/checkpoints/rl_best.pt --dataset xsum --max_samples 500
"""

import argparse
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from config import Config
from inference import Summarizer
from data.dataset import get_dataloader
from evaluation.metrics import compute_all_metrics, HUMAN_EVAL_CRITERIA

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
logger = logging.getLogger(__name__)


def evaluate(config, summarizer, split="test", max_samples=None):
    """Run full evaluation on a dataset split."""
    loader = get_dataloader(
        config, split=split, max_samples=max_samples, shuffle=False, batch_size=16
    )

    all_preds = []
    all_refs = []
    all_articles = []

    logger.info("Generating summaries on '%s' split...", split)
    for i, batch in enumerate(loader):
        texts = list(batch["article_text"])
        refs = list(batch["summary_text"])

        preds = summarizer.summarize_batch(texts)

        all_preds.extend(preds)
        all_refs.extend(refs)
        all_articles.extend(texts)

        if (i + 1) % 10 == 0:
            logger.info("  Processed %d batches", i + 1)

    # Compute metrics
    logger.info("Computing metrics over %d samples...", len(all_preds))
    scores = compute_all_metrics(all_preds, all_refs)

    # Length statistics
    pred_lens = [len(p.split()) for p in all_preds]
    ref_lens = [len(r.split()) for r in all_refs]
    art_lens = [len(a.split()) for a in all_articles]

    import numpy as np

    length_stats = {
        "avg_article_words": float(np.mean(art_lens)),
        "avg_reference_words": float(np.mean(ref_lens)),
        "avg_prediction_words": float(np.mean(pred_lens)),
        "compression_ratio": float(np.mean(art_lens)) / max(float(np.mean(pred_lens)), 1),
    }

    results = {
        "metrics": scores,
        "length_stats": length_stats,
        "num_samples": len(all_preds),
    }

    return results, all_preds, all_refs


def main():
    parser = argparse.ArgumentParser(description="Evaluate GAN Summarizer")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--generator", type=str, default="facebook/bart-base")
    parser.add_argument("--dataset", type=str, default="cnn_dailymail")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max_samples", type=int, default=1000)
    parser.add_argument("--output_file", type=str, default=None)
    args = parser.parse_args()

    config = Config(
        generator_name=args.generator,
        dataset_name=args.dataset,
        max_test_samples=args.max_samples,
    )
    summarizer = Summarizer(config, args.checkpoint)

    results, preds, refs = evaluate(
        config, summarizer, split=args.split, max_samples=args.max_samples
    )

    # Print results
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    for metric, value in results["metrics"].items():
        print(f"  {metric:12s} : {value:.4f}")
    print("-" * 60)
    print("  Length Statistics:")
    for key, value in results["length_stats"].items():
        print(f"    {key:25s} : {value:.1f}")
    print("=" * 60)

    print("\n🔍 Sample Predictions:")
    for i in range(min(3, len(preds))):
        print(f"\n  Reference : {refs[i][:200]}...")
        print(f"  Predicted : {preds[i][:200]}...")
        print()

    print(HUMAN_EVAL_CRITERIA)

    # Save results
    output_path = args.output_file or os.path.join(
        config.results_dir, "evaluation_results.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s", output_path)


if __name__ == "__main__":
    main()
