"""
app.py – Gradio web interface for the GAN Text Summarizer.

Launch with:
    python app.py
    python app.py --checkpoint outputs/checkpoints/rl_best.pt
"""

import argparse
import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import Config
from inference import Summarizer
from evaluation.metrics import compute_rouge

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Global summarizer (loaded once) ────────────────────────────────
_summarizer = None


def get_summarizer(checkpoint=None, generator="facebook/bart-base"):
    global _summarizer
    if _summarizer is None:
        config = Config(generator_name=generator)
        _summarizer = Summarizer(config, checkpoint)
    return _summarizer


def generate_summary(
    article_text: str,
    num_beams: int,
    length_penalty: float,
    min_length: int,
    max_length: int,
):
    """Main callback: generate summary, compute metrics, create charts."""
    if not article_text or not article_text.strip():
        return "⚠️ Please paste an article.", "", None

    summarizer = get_summarizer()

    # Generate summary
    summary = summarizer.summarize(
        article_text,
        num_beams=int(num_beams),
        length_penalty=float(length_penalty),
        min_length=int(min_length),
        max_length=int(max_length),
    )

    # Compute ROUGE (comparing with article as a rough reference isn't ideal,
    # but we show it as a self-reference quality indicator)
    rouge = compute_rouge([summary], [article_text])
    metrics_text = (
        f"ROUGE-1: {rouge['rouge1']:.4f}\n"
        f"ROUGE-2: {rouge['rouge2']:.4f}\n"
        f"ROUGE-L: {rouge['rougeL']:.4f}"
    )

    # Length comparison chart
    art_words = len(article_text.split())
    sum_words = len(summary.split())
    compression = (1 - sum_words / max(art_words, 1)) * 100

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Bar chart
    bars = axes[0].bar(
        ["Article", "Summary"],
        [art_words, sum_words],
        color=["#4A90D9", "#50C878"],
        edgecolor="white",
        linewidth=1.5,
    )
    axes[0].set_ylabel("Word Count", fontweight="bold")
    axes[0].set_title("Length Comparison", fontweight="bold")
    for bar, val in zip(bars, [art_words, sum_words]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            str(val),
            ha="center",
            fontweight="bold",
        )

    # ROUGE bar chart
    rouge_keys = ["rouge1", "rouge2", "rougeL"]
    rouge_vals = [rouge[k] for k in rouge_keys]
    r_bars = axes[1].bar(
        ["ROUGE-1", "ROUGE-2", "ROUGE-L"],
        rouge_vals,
        color=["#FF6B6B", "#FFD93D", "#6BCB77"],
        edgecolor="white",
        linewidth=1.5,
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("F-measure", fontweight="bold")
    axes[1].set_title("ROUGE Scores", fontweight="bold")
    for bar, val in zip(r_bars, rouge_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            fontweight="bold",
            fontsize=9,
        )

    plt.tight_layout()

    stats_text = (
        f"📊 Article: {art_words} words  |  "
        f"Summary: {sum_words} words  |  "
        f"Compression: {compression:.1f}%"
    )

    return summary, f"{metrics_text}\n\n{stats_text}", fig


# ── Gradio UI ──────────────────────────────────────────────────────
def build_ui():
    """Build the Gradio interface."""
    with gr.Blocks(
        title="GAN Text Summarizer",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="emerald",
        ),
    ) as demo:
        gr.Markdown(
            """
            # 🧠 GAN-Based Text Summarizer
            **Automatic Abstractive Summarization** powered by adversarial training.

            Paste any article below and click **Generate Summary** to see the results.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                article_input = gr.Textbox(
                    label="📄 Article Text",
                    placeholder="Paste your article here...",
                    lines=15,
                    max_lines=30,
                )
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    num_beams = gr.Slider(
                        minimum=1, maximum=10, value=4, step=1,
                        label="Beam Width",
                    )
                    length_penalty = gr.Slider(
                        minimum=0.5, maximum=5.0, value=2.0, step=0.1,
                        label="Length Penalty",
                    )
                    min_length = gr.Slider(
                        minimum=10, maximum=100, value=30, step=5,
                        label="Minimum Summary Length",
                    )
                    max_length = gr.Slider(
                        minimum=50, maximum=300, value=142, step=10,
                        label="Maximum Summary Length",
                    )

                generate_btn = gr.Button(
                    "🚀 Generate Summary",
                    variant="primary",
                    size="lg",
                )

            with gr.Column(scale=1):
                summary_output = gr.Textbox(
                    label="📝 Generated Summary",
                    lines=8,
                    interactive=False,
                )
                metrics_output = gr.Textbox(
                    label="📊 Evaluation Metrics",
                    lines=6,
                    interactive=False,
                )
                chart_output = gr.Plot(label="📈 Analysis Charts")

        # Wire up the callback
        generate_btn.click(
            fn=generate_summary,
            inputs=[article_input, num_beams, length_penalty, min_length, max_length],
            outputs=[summary_output, metrics_output, chart_output],
        )

        # Example articles
        gr.Examples(
            examples=[
                [
                    "The Amazon rainforest, often referred to as the 'lungs of the Earth,' "
                    "produces about 20 percent of the world's oxygen. It spans across nine "
                    "countries in South America and contains approximately 390 billion "
                    "individual trees divided into 16,000 species. However, deforestation "
                    "has been accelerating at an alarming rate, with an estimated 17 percent "
                    "of the forest lost in the last 50 years. Scientists warn that continued "
                    "destruction could push the ecosystem past a tipping point, transforming "
                    "it from a carbon sink into a carbon source, which would have devastating "
                    "consequences for global climate change."
                ],
                [
                    "Artificial intelligence has made remarkable strides in recent years, "
                    "particularly in the field of natural language processing. Large language "
                    "models can now generate human-like text, translate between languages, "
                    "and even write computer code. However, these advances come with "
                    "significant ethical concerns, including bias in training data, the "
                    "potential for misuse in generating misinformation, and the environmental "
                    "impact of training large models. Researchers are working to address "
                    "these challenges while continuing to push the boundaries of what AI "
                    "can achieve."
                ],
            ],
            inputs=[article_input],
        )

        gr.Markdown(
            """
            ---
            **Architecture**: BART Generator + RoBERTa Discriminator with adversarial training & RL fine-tuning (REINFORCE + ROUGE reward).
            """
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="GAN Summarizer – Web UI")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--generator", type=str, default="facebook/bart-base")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    get_summarizer(args.checkpoint, args.generator)

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
