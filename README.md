# 🧠 Automatic Text Summarization Using GAN-Based Model

A **production-ready, research-quality** GAN-based abstractive text summarization system combining adversarial training with reinforcement learning for human-like summary generation.

---

## 📌 Problem Statement

Traditional sequence-to-sequence summarization models suffer from **exposure bias** — during training they see ground-truth tokens, but at inference they must rely on their own predictions. This mismatch degrades output quality.

Our system addresses this by:
- **Adversarial training** — A discriminator pushes the generator to produce summaries indistinguishable from human-written ones.
- **Reinforcement learning** — Policy gradient (REINFORCE) directly optimises for ROUGE, the evaluation metric, rather than proxy cross-entropy.
- **Scheduled sampling** — Gradually transitions from teacher forcing to self-generated tokens during pre-training.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     GAN Architecture                        │
│                                                             │
│   ┌──────────────────┐           ┌────────────────────┐     │
│   │  Generator (G)    │   fake    │  Discriminator (D) │     │
│   │  BART Encoder-    │─────────►│  RoBERTa + MLP     │     │
│   │  Decoder          │           │  Classification    │     │
│   │                   │           │                    │     │
│   │  Input: Article   │           │  Input: (Article,  │     │
│   │  Output: Summary  │           │         Summary)   │     │
│   └──────────────────┘           │  Output: Real/Fake │     │
│           ▲                       └────────────────────┘     │
│           │ Policy Gradient                    ▲             │
│           │ (ROUGE reward)                     │             │
│           └────────── Adversarial Loss ────────┘             │
└─────────────────────────────────────────────────────────────┘
```

### Generator
- **Backbone**: BART-base (or T5) encoder-decoder Transformer
- **Decoding**: Beam search with length penalty and n-gram blocking
- **Sampling**: Temperature-based multinomial for RL, scheduled sampling for pre-training

### Discriminator
- **Backbone**: RoBERTa-base encoder
- **Classifier**: 2-layer MLP with GELU activation on [CLS] token
- **Input**: Concatenated `[CLS] article [SEP] summary [SEP]`

### Loss Functions
| Component | Formula |
|-----------|---------|
| Generator CE | `L_CE = -Σ log P(y_t \| y<t, x)` |
| Adversarial | `L_adv = -log D(x, G(x))` |
| RL (REINFORCE) | `L_RL = -R(ŷ, y*) · Σ log P(ŷ_t)` |
| **Combined G** | **`L_G = L_CE + λ·L_adv + α·L_RL`** |
| Discriminator | `L_D = -[log D(x,y*) + log(1-D(x,ŷ))]` |

---

## 📁 Project Structure

```
Ai_Text_Summarizer/
├── config.py                  # Central configuration
├── train.py                   # Training entry-point (CLI)
├── inference.py               # Single / batch inference
├── evaluate_model.py          # Full evaluation pipeline
├── app.py                     # Gradio web UI
├── requirements.txt           # Dependencies
│
├── models/
│   ├── generator.py           # BART/T5 Generator
│   ├── discriminator.py       # RoBERTa Discriminator
│   └── gan.py                 # GAN orchestration & losses
│
├── data/
│   ├── dataset.py             # Dataset loading & tokenisation
│   └── preprocessing.py       # Text cleaning & stats
│
├── training/
│   ├── trainer.py             # 4-phase GANTrainer
│   └── utils.py               # Seeds, checkpoints, scheduling
│
├── evaluation/
│   └── metrics.py             # ROUGE, BLEU, METEOR
│
└── visualization/
    └── attention_vis.py       # Cross-attention heatmaps
```

---

## ⚙️ Installation

```bash
# Clone or navigate to the project
cd Ai_Text_Summarizer

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (done automatically on first run)
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('wordnet')"
```

---

## 🚀 Training

### Full pipeline (all 4 phases)

```bash
python train.py --dataset cnn_dailymail --fp16
```

### Individual phases

```bash
# Phase 1: Pre-train Generator
python train.py --phase pretrain_gen --pretrain_epochs 5

# Phase 2: Pre-train Discriminator
python train.py --phase pretrain_disc

# Phase 3: Adversarial training
python train.py --phase adversarial --adv_epochs 5

# Phase 4: RL fine-tuning
python train.py --phase rl --rl_epochs 3
```

### Quick test run (tiny dataset)

```bash
python train.py --max_train_samples 100 --max_val_samples 50 --pretrain_epochs 1
```

### Training phases explained

| Phase | Description | Loss |
|-------|-------------|------|
| 1. Pretrain G | Teacher forcing + scheduled sampling | Cross-Entropy |
| 2. Pretrain D | Train on real vs generated summaries | Binary CE |
| 3. Adversarial | Alternate G/D updates | CE + λ·Adversarial |
| 4. RL Fine-tune | REINFORCE with ROUGE reward | Policy Gradient |

### Monitor with TensorBoard

```bash
tensorboard --logdir outputs/logs
```

---

## 📊 Evaluation

```bash
python evaluate_model.py \
    --checkpoint outputs/checkpoints/rl_best.pt \
    --dataset cnn_dailymail \
    --max_samples 1000
```

**Metrics computed**: ROUGE-1, ROUGE-2, ROUGE-L, BLEU-4, METEOR

---

## 💻 Inference

### Command line

```bash
python inference.py --checkpoint outputs/checkpoints/rl_best.pt \
    --text "Your article text here..."
```

### Interactive mode

```bash
python inference.py --checkpoint outputs/checkpoints/rl_best.pt --interactive
```

### Web UI (Gradio)

```bash
python app.py --checkpoint outputs/checkpoints/rl_best.pt
# Opens at http://localhost:7860
```

The web app allows you to:
- Paste any article
- Adjust beam width, length penalty, min/max length
- View generated summary, ROUGE scores, and length comparison charts

---

## 📚 Supported Datasets

| Dataset | Source | Size |
|---------|--------|------|
| CNN/DailyMail | News articles | 300K+ |
| XSum | BBC articles | 200K+ |
| arXiv | Scientific papers | 200K+ |
| PubMed | Biomedical papers | 130K+ |

```bash
python train.py --dataset xsum
python train.py --dataset scientific_papers --dataset_subset arxiv
python train.py --dataset scientific_papers --dataset_subset pubmed
```

---

## 📈 Expected Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|---------|---------|---------|
| BART-base (baseline) | ~42.0 | ~19.5 | ~39.0 |
| + Adversarial Training | ~43.5 | ~20.5 | ~40.2 |
| + RL Fine-tuning | ~44.2 | ~21.0 | ~41.0 |

*Results on CNN/DailyMail test set. Actual numbers depend on training duration and hardware.*

---

## 🔬 Advanced Features

- **Mixed precision (FP16)** — 2× faster training on NVIDIA GPUs
- **Gradient accumulation** — Train with effective large batch sizes
- **Beam search** — With length penalty and n-gram blocking
- **Attention visualization** — Cross-attention heatmap plots
- **Early stopping** — Monitor validation ROUGE-L
- **Checkpoint management** — Save best + periodic checkpoints
- **TensorBoard** — Real-time loss, reward, and metric tracking

---

## 🔮 Future Improvements

1. **Larger backbones** — BART-large, T5-large, Pegasus
2. **Factual consistency** — FactCC / BARTScore discriminator
3. **Multi-document summarization**
4. **Knowledge-distillation** for faster inference
5. **Controllable generation** — Length, style, focus control
6. **RLHF** — Human feedback instead of automatic ROUGE reward
7. **Mixture of Experts (MoE)** for scaling
8. **Quantization** for edge/mobile deployment

---

## 📄 Technical Stack

| Component | Technology |
|-----------|-----------|
| Deep Learning | PyTorch |
| NLP Models | HuggingFace Transformers |
| Datasets | HuggingFace Datasets |
| Metrics | rouge-score, NLTK |
| Visualization | TensorBoard, Matplotlib, Seaborn |
| Web UI | Gradio |

---

## 📖 References

- Goodfellow et al., "Generative Adversarial Nets" (2014)
- Lewis et al., "BART: Denoising Sequence-to-Sequence Pre-training" (2019)
- Liu & Lapata, "Text Summarization with Pretrained Encoders" (2019)
- Williams, "Simple Statistical Gradient-Following Algorithms" (REINFORCE, 1992)
- Bengio et al., "Scheduled Sampling for Sequence Prediction" (2015)
"# Ai_Text_Summarizer" 
