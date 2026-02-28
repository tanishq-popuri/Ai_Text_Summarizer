"""
inference.py – Generate summaries from a trained model checkpoint.

Usage
─────
    python inference.py --checkpoint outputs/checkpoints/rl_best.pt \
                        --text "Your article text here..."

    python inference.py --checkpoint outputs/checkpoints/rl_best.pt \
                        --file article.txt

    python inference.py --checkpoint outputs/checkpoints/rl_best.pt \
                        --interactive
"""

import argparse
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from config import Config
from models.generator import Generator
from training.utils import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


class Summarizer:
    """High-level inference wrapper around a trained Generator."""

    def __init__(self, config: Config, checkpoint_path: str = None):
        self.config = config
        self.device = torch.device(config.device)
        self.generator = Generator(config).to(self.device)

        if checkpoint_path and os.path.isfile(checkpoint_path):
            state = load_checkpoint(checkpoint_path, map_location=self.device)
            self.generator.load_state_dict(
                state.get("generator_state", state), strict=False
            )
            logger.info("Loaded checkpoint: %s", checkpoint_path)
        else:
            logger.warning(
                "No checkpoint loaded – using pre-trained %s weights.",
                config.generator_name,
            )

        self.generator.eval()
        self.tokenizer = self.generator.tokenizer

    @torch.no_grad()
    def summarize(
        self,
        text: str,
        num_beams: int = None,
        length_penalty: float = None,
        min_length: int = None,
        max_length: int = None,
    ) -> str:
        """Generate a summary for a single document."""
        inputs = self.tokenizer(
            text,
            max_length=self.config.max_source_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        ).to(self.device)

        output = self.generator.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            num_beams=num_beams,
            length_penalty=length_penalty,
            min_length=min_length,
            max_length=max_length,
        )
        summary = self.tokenizer.decode(
            output.sequences[0], skip_special_tokens=True
        )
        return summary

    @torch.no_grad()
    def summarize_batch(self, texts: list, **kwargs) -> list:
        """Generate summaries for a list of documents."""
        return [self.summarize(t, **kwargs) for t in texts]


def main():
    parser = argparse.ArgumentParser(description="GAN Summarizer – Inference")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--generator", type=str, default="facebook/bart-base")
    parser.add_argument("--text", type=str, default=None, help="Article text")
    parser.add_argument("--file", type=str, default=None, help="Article file path")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--length_penalty", type=float, default=2.0)
    parser.add_argument("--min_length", type=int, default=30)
    parser.add_argument("--max_length", type=int, default=142)
    args = parser.parse_args()

    config = Config(generator_name=args.generator)
    summarizer = Summarizer(config, args.checkpoint)

    if args.text:
        summary = summarizer.summarize(
            args.text,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty,
            min_length=args.min_length,
            max_length=args.max_length,
        )
        print("\n" + "=" * 60)
        print("  GENERATED SUMMARY")
        print("=" * 60)
        print(summary)
        print("=" * 60)

    elif args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
        summary = summarizer.summarize(text, num_beams=args.num_beams)
        print("\n" + "=" * 60)
        print("  GENERATED SUMMARY")
        print("=" * 60)
        print(summary)

    elif args.interactive:
        print("\n📝 GAN Text Summarizer – Interactive Mode")
        print("Type your article (end with an empty line), or 'quit' to exit.\n")
        while True:
            lines = []
            print("Article > ", end="")
            while True:
                line = input()
                if line.strip() == "":
                    break
                if line.strip().lower() == "quit":
                    print("Goodbye!")
                    return
                lines.append(line)

            text = " ".join(lines)
            if text.strip():
                summary = summarizer.summarize(text, num_beams=args.num_beams)
                print(f"\n📄 Summary: {summary}\n")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
