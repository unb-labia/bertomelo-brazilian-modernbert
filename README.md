# BERTomelo: ModernBERT for Brazilian Portuguese

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/unb-labia/BERTomelo-ModernBERT-Large-v1)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

BERTomelo 🐶 is a variant of BERT encoders built upon the **ModernBERT** architecture. Pre-trained from scratch on the **Classified Common Crawl Corpus for Portuguese (ClassiCC PT)**, it is specifically tailored and specialized for the Portuguese language. 

BERTomelo bridges the gap left by older Brazilian BERT models by introducing native long-context capabilities (pre-trained on 1,024 tokens but extensible to up to 8,192 tokens), making it ideal for tasks that require processing extensive documents, while mirroring the hardware efficiency of the ModernBERT reference architecture.

BERTomelo leverages recent advancements in transformer design integrated into the ModernBERT architecture:
* **Rotary Positional Embeddings (RoPE):** Facilitates robust long-context support by encoding positional information through rotation, allowing for better extrapolation to larger sequence lengths.
* **Local-Global Alternating Attention:** Optimizes computational efficiency by alternating between local attention (focusing on neighboring tokens) and global attention (capturing dependencies across the entire sequence).
* **Unpadding and FlashAttention 2:** Enhances hardware-level efficiency by removing unnecessary padding tokens and utilizing an IO-aware attention implementation to maximize token throughput.

The pre-training of BERTomelo encompasses **386.48 billion tokens**. The custom tokenizer is sourced from ModBERTBr, trained using a Unigram algorithm on the BrWaC corpus and the Wikipedia Portuguese dataset.

### Available Models

| Model Variant | Layers | Parameters | Context Window |
| :--- | :---: | :---: | :---: |
| **BERTomelo Base** | 22 | 136 Million | 1,024 - 8,192 tokens |
| **BERTomelo Large** | 28 | 377 Million | 1,024 - 8,192 tokens |

---

## 🚀 Quickstart (Inference)

Details regarding the inference usage can be found on the related HuggingFace page of BERTomelo.

## 📊 Evaluation Benchmarks

The following table summarizes the performance of BERTomelo compared to other prominent models for Brazilian Portuguese across Semantic Textual Similarity (STS), Recognizing Textual Entailment (RTE), and Named Entity Recognition (NER).

| Model | STS MSE ↓ | STS Pearson ↑ | RTE F1 ↑ | RTE Acc ↑ | NER F1 ↑ | NER Recall ↑ | NER Prec ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mBERT | 0.597 | 0.801 | 84.45% | 84.52% | 88.50% | 90.45% | 86.63% |
| BERTimbau Base | 0.580 | 0.836 | 89.20% | 89.20% | 90.48% | 91.64% | 89.35% |
| BERTuguês | 0.583 | 0.823 | 86.27% | 86.40% | 89.56% | 90.59% | 88.55% |
| ModernBERT (English) | 0.514 | 0.790 | 81.09% | 81.17% | 75.76% | 78.03% | 73.61% |
| ModBERTBr | 0.509 | 0.812 | 85.28% | 85.42% | 90.08% | 92.40% | 87.88% |
| **BERTomelo Base** | 0.425 | 0.833 | 87.65% | 87.70% | **91.37%** | **92.29%** | **90.46%** |
|  |  |  |  |  |  |  |  |
| BERTimbau Large | 0.500 | **0.852** | **90.04%** | **90.04%** | 90.54% | 92.24% | 88.90% |
| Albertina 900M | 0.570 | 0.853 | 89.09% | 89.09% | 87.28% | 91.43% | 83.49% |
| **BERTomelo Large** | **0.401** | 0.849 | 89.21% | 89.26% | **91.05%** | **92.75%** | **89.42%** |

---

## 🛠️ Repository & Training Pipeline

This repository contains the complete, reproducible pipeline used to process the Portuguese corpora, train the Unigram tokenizer, and execute the distributed training runs.

### Directory Structure

```text
BERTomelo/
├── preprocessing/                
│   ├── configs.py                 # Preprocessing configuration and paths
│   ├── preprocessor.py            # Main data execution script
│   ├── data_collect/              # Scripts to pull ClassiCC PT, BrWac, etc.
│   ├── data_preprocessing/        # Heuristic filtering and tokenizer training
│   └── utils/                     # Text cleaning and health-check diagnostics
├── scripts/                       
│   ├── evaluate_downstream.py     # Fine-tuning scripts for NER, STS, RTE
│   └── debug_script.py            # Hardware/OOM diagnostic tools
├── trainers/    
│   ├── train_base.py              # Base model MLM pre-training script
│   ├── train_large.py             # Large model MLM pre-training script
└── README.md
```

### 1. Environment Setup

We highly recommend using `uv` or `conda` to manage dependencies. Ensure you have Flash Attention 2 installed for optimal throughput.

```bash
git clone [https://github.com/unb-labia/bertomelo-encoder.git](https://github.com/unb-labia/bertomelo-encoder.git)
cd bertomelo-encoder
pip install -r requirements.txt
```

### 2. Data Preparation

To download the corpora, apply quality-filtering heuristics, and train the Unigram tokenizer, configure the paths in `preprocessing/configs.py` and run:

```bash
python -m preprocessing.preprocessor
```

### 3. Pre-Training

The training scripts are designed to be run on multi-GPU nodes using Hugging Face Accelerate. Ensure your Accelerate config is properly set up (`accelerate config`), then run:

```bash
accelerate launch scripts/train_large.py
```

*Note: Due to the ModernBERT architecture and Flash Attention 2, these scripts are made for clusters like AMD ROCm*

### 4. Downstream Evaluation

To fine-tune a pre-trained checkpoint on specific tasks (NER, RTE, STS, or evaluate MLM Perplexity):

```bash
python scripts/evaluate_downstream.py ner
```

Changing the task you wish to evaluate.

---

## ⚠️ Limitations

* **Long-Context Evaluation:** The evaluation process currently lacks the availability of standardized long-context benchmarks specifically designed for the Portuguese language.
* **Sequence Packing:** The current open-source release does not yet incorporate the sequence packing mechanism, which may affect optimal token throughput in specific highly-variable sequence training scenarios.
* **Bias:** As with all models trained on large-scale web data, BERTomelo may reflect cultural or linguistic biases present in the ClassiCC PT and Common Crawl datasets.

## 🤝 Acknowledgments

This project was developed at the **Laboratory of Artificial Intelligence (UnB-LABIA)** at the **University of Brasília (UnB)**.

This work was supported in part by **Advanced Micro Devices, Inc.** under the **AMD AI & HPC Cluster Program**.

We express our deep appreciation to the respective authors for providing the **ClassiCC-PT**, **ASSIN2**, and **LeNER-BR** datasets. Furthermore, we acknowledge the developers of **ModBERTBr** for their foundational work in adapting this architecture for the Brazilian Portuguese language.

## 📝 Citation

If you use BERTomelo in your research, please cite our repository and upcoming paper:

```bibtex
@misc{bertomelo2024,
  <!-- author = {Laboratory of Artificial Intelligence (UnB-LABIA)},
  title = {BERTomelo: ModernBERT for Brazilian Portuguese},
  year = {2024},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{[https://github.com/unb-labia/BERTomelo](https://github.com/unb-labia/BERTomelo)}} -->
}
```
