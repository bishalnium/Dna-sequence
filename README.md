# DNA Sequence Species Classifier using DNABERT-2

A deep learning pipeline that classifies DNA sequences into three species — **Human**, **Chimpanzee**, and **Jaguar** — using a fine-tuned [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M) transformer model from HuggingFace.

---

## Table of Contents

- [Overview](#overview)
- [Model Performance](#model-performance)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup Guide (Step-by-Step)](#setup-guide-step-by-step)
  - [1. Extract the Project](#1-extract-the-project)
  - [2. Install Python](#2-install-python)
  - [3. Create Virtual Environment](#3-create-virtual-environment)
  - [4. Install PyTorch (GPU)](#4-install-pytorch-gpu)
  - [5. Install Other Dependencies](#5-install-other-dependencies)
  - [6. Verify GPU Access](#6-verify-gpu-access)
- [How to Use](#how-to-use)
  - [Step 1: Preprocessing (Optional)](#step-1-preprocessing-optional)
  - [Step 2: Training the Model](#step-2-training-the-model)
  - [Step 3: Evaluation](#step-3-evaluation)
  - [Step 4: Gradient Saliency Maps](#step-4-gradient-saliency-maps)
- [Model Architecture](#model-architecture)
- [Dataset Details](#dataset-details)
- [Training Configuration](#training-configuration)
- [Output Files](#output-files)
- [Transferring the Project](#transferring-the-project)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project uses **DNABERT-2** (`zhihan1996/DNABERT-2-117M`), a 117M-parameter pre-trained transformer model designed specifically for DNA sequences. The model uses a Byte Pair Encoding (BPE) tokenizer instead of fixed k-mer tokenization, making it more efficient at capturing multi-scale genomic patterns.

The pipeline:
1. **Preprocesses** raw FASTA DNA sequences into 150-nucleotide chunks with noise injection
2. **Fine-tunes** DNABERT-2 on labeled DNA sequences for 3-class species classification
3. **Evaluates** the fine-tuned model against the zero-shot (un-trained) baseline
4. **Visualizes** which DNA regions the model focuses on using gradient saliency maps

---

## Model Performance

### Fine-Tuned DNABERT-2 (After Training)

| Metric         | Value      |
|----------------|------------|
| Test Accuracy  | **78.36%** |
| Macro F1 Score | **78.63%** |
| Clean Accuracy | 79.17%     |
| Noisy Accuracy | 76.36%     |

### Per-Class Performance

| Species      | Precision | Recall | F1-Score | Support |
|--------------|-----------|--------|----------|---------|
| Human        | 0.8285    | 0.7923 | 0.8100   | 3,000   |
| Chimpanzee   | 0.9165    | 0.7203 | 0.8066   | 3,000   |
| Jaguar       | 0.6663    | 0.8380 | 0.7424   | 3,000   |

### Confusion Matrix

```
              Predicted
              Human  Chimp  Jaguar
Actual Human   2377     60    563
Actual Chimp    143   2161    696
Actual Jaguar   349    137   2514
```

### Comparison with Base Model

| Model                          | Accuracy | Macro F1 |
|--------------------------------|----------|----------|
| Fine-tuned DNABERT-2           | 78.36%   | 78.63%   |
| Base DNABERT-2 (Zero-Shot)     | 30.67%   | 30.46%   |
| Random Baseline (3 classes)    | 33.33%   | 33.33%   |

Fine-tuning gives a **+48 percentage point improvement** over the base HuggingFace model.

---

## Project Structure

```
DNA_SEQ/
|
|-- dna_preprocessing_pipeline.py    # Step 1: Converts raw FASTA files to training CSV
|-- dnabert2_retrain.py              # Step 2: Fine-tunes DNABERT-2 on the dataset
|-- run_evaluation.py                # Step 3: Evaluates fine-tuned vs base model
|-- generate_attention_maps_v2.py    # Step 4: Creates gradient saliency visualizations
|
|-- dnabert_dataset.csv              # Training dataset (45,000 sequences)
|-- dnabert_dataset_metadata.json    # Dataset metadata (label mapping, stats)
|-- requirements.txt                 # Python dependencies
|-- .gitignore                       # Excludes large model files from Git
|-- README.md                        # This file
|
|-- dnabert2_output/                 # All outputs (created after training)
    |-- best_model_state.pt          # Fine-tuned model weights (~468 MB)
    |-- best_model/                  # Fine-tuned model in HuggingFace format
    |   |-- config.json
    |   |-- model.safetensors
    |-- base_model_zeroshot/         # Base (untrained) model for comparison
    |   |-- config.json
    |   |-- model.safetensors
    |   |-- tokenizer.json
    |-- tokenizer/                   # Saved BPE tokenizer
    |-- training_logs.json           # Per-epoch metrics (loss, accuracy, F1)
    |-- evaluation_results.json      # Final test set results
    |-- confusion_matrix.png         # Test set confusion matrix
    |-- attention_maps/              # 12 gradient saliency visualizations
    |   |-- saliency_sample_01.png
    |   |-- ...
    |-- eval_report/                 # Comparative evaluation outputs
        |-- evaluation_report.json
        |-- confusion_finetuned.png
        |-- confusion_base.png
        |-- training_curves.png
```

---

## Requirements

### Hardware

| Component | Minimum           | Recommended       |
|-----------|-------------------|-------------------|
| GPU       | NVIDIA GPU, 4 GB VRAM | NVIDIA RTX 3050+ |
| RAM       | 8 GB              | 16 GB             |
| Disk      | 5 GB free          | 10 GB free        |

> **Note:** Training was performed on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM)**.
> The code also works on CPU but training will be extremely slow (10x+ slower).

### Software

| Software       | Version    |
|----------------|------------|
| Python         | 3.10 - 3.12 |
| PyTorch        | 2.0+ (with CUDA) |
| Transformers   | 4.38.x     |
| CUDA Toolkit   | 11.8 or 12.1 |

---

## Setup Guide (Step-by-Step)

### 1. Extract the Project

If you received this as a ZIP file:
```
1. Right-click the ZIP file → "Extract All..."
2. Choose a location (e.g., C:\Users\YourName\Documents\DNA_SEQ)
3. Open a terminal (PowerShell or Command Prompt) in that folder
```

### 2. Install Python

Download Python **3.12** from [python.org](https://www.python.org/downloads/).

**IMPORTANT during installation:**
- Check the box **"Add Python to PATH"**
- Click "Install Now"

Verify installation:
```powershell
python --version
# Should show: Python 3.12.x
```

### 3. Create Virtual Environment

```powershell
# Navigate to the project folder
cd C:\Users\YourName\Documents\DNA_SEQ

# Create virtual environment
python -m venv .venv

# Activate it (PowerShell)
.\.venv\Scripts\Activate.ps1

# Activate it (Command Prompt)
.\.venv\Scripts\activate.bat
```

> If PowerShell gives a "scripts disabled" error, run this first:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```

### 4. Install PyTorch (GPU)

Visit [pytorch.org](https://pytorch.org/get-started/locally/) and select your CUDA version, or use:

**For CUDA 12.1 (most modern NVIDIA GPUs):**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**For CUDA 11.8 (older GPUs):**
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CPU only (no NVIDIA GPU):**
```powershell
pip install torch torchvision torchaudio
```

### 5. Install Other Dependencies

```powershell
pip install -r requirements.txt
```

Or install manually:
```powershell
pip install transformers==4.38.2
pip install scikit-learn==1.8.0
pip install pandas==2.2.3
pip install matplotlib==3.10.0
pip install seaborn==0.13.2
pip install tqdm==4.67.1
pip install einops
pip install triton
```

### 6. Verify GPU Access

```powershell
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 3050 Laptop GPU
```

---

## How to Use

### Step 1: Preprocessing (Optional)

> **Skip this step if `dnabert_dataset.csv` already exists** (it's included in the project).

If you want to regenerate the dataset from raw FASTA files:

```powershell
python dna_preprocessing_pipeline.py
```

This will:
- Load FASTA files from `data/` directory (Human, Chimpanzee, Jaguar genomes)
- Split sequences into 150-nucleotide chunks
- Inject controlled noise (~2% substitution rate) into ~30% of sequences
- Save `dnabert_dataset.csv` (45,000 sequences, 15,000 per species)

### Step 2: Training the Model

```powershell
python dnabert2_retrain.py
```

**What happens:**
1. Loads the pre-trained DNABERT-2 model from HuggingFace (auto-downloads ~468 MB on first run)
2. Splits dataset: 72% train / 8% validation / 20% test
3. Fine-tunes for up to 10 epochs with early stopping (patience = 3)
4. Saves the best model weights to `dnabert2_output/`
5. Runs test evaluation and generates confusion matrix
6. Creates 12 gradient saliency maps

**Expected runtime:** ~3.5 hours on RTX 3050 (4 GB VRAM)

**Expected output:**
```
Device: NVIDIA GeForce RTX 3050 Laptop GPU (4.0 GB VRAM)
Loading dataset: dnabert_dataset.csv
  Total: 45,000 sequences
  Train: 32,400  Val: 3,600  Test: 9,000

Training started...
Epoch 01 | train_loss=0.8676 | val_acc=0.7397 | val_macro_f1=0.7425
Epoch 02 | train_loss=0.7237 | val_acc=0.7614 | val_macro_f1=0.7656
Epoch 03 | train_loss=0.6777 | val_acc=0.7825 | val_macro_f1=0.7848  ← BEST
...
Test Accuracy  : 0.7836 (78.36%)
Macro F1       : 0.7863 (78.63%)
```

### Step 3: Evaluation

```powershell
python run_evaluation.py
```

**What happens:**
1. Loads the fine-tuned model from `dnabert2_output/best_model_state.pt`
2. Evaluates on the test set (9,000 sequences)
3. Loads the base DNABERT-2 model (zero-shot, no training) for comparison
4. Generates confusion matrices for both models
5. Plots training curves (loss and accuracy over epochs)
6. Saves a full JSON evaluation report

**Outputs saved to:** `dnabert2_output/eval_report/`

### Step 4: Gradient Saliency Maps

```powershell
python generate_attention_maps_v2.py
```

**What happens:**
1. Loads the fine-tuned model
2. Picks 12 random test sequences (4 per species)
3. Computes gradient-based saliency (which DNA k-mers the model focuses on)
4. Saves heatmap visualizations with top-8 most important tokens highlighted

> **Why gradient saliency instead of attention?**
> DNABERT-2 uses MosaicBERT's flash-attention (`BertUnpadSelfAttention`) which
> does NOT return attention weight matrices. Gradient saliency achieves the same
> interpretability goal by measuring how much each input token affects the output.

**Outputs saved to:** `dnabert2_output/attention_maps/`

---

## Model Architecture

```
DNABERT-2 (zhihan1996/DNABERT-2-117M)
|
|-- Base: Modified BERT (MosaicBERT) with Flash Attention
|-- Parameters: 117,070,851 (all trainable during fine-tuning)
|-- Tokenizer: Byte Pair Encoding (BPE) — not fixed k-mer
|-- Input: DNA sequences converted to 6-mer overlapping tokens
|-- Max sequence length: 256 tokens
|-- Output: 3-class softmax (Human / Chimpanzee / Jaguar)
|
|-- Classification Head:
    |-- Pooler: [CLS] token → 768-dim hidden state
    |-- Dropout: 0.15
    |-- Linear: 768 → 3 (num_labels)
```

---

## Dataset Details

| Property               | Value              |
|------------------------|--------------------|
| Total sequences        | 45,000             |
| Sequences per class    | 15,000 (balanced)  |
| Sequence length        | 150 nucleotides    |
| Noisy sequences        | ~28.8% of total    |
| Noise type             | Random substitution |
| Substitution rate      | 2% per noisy seq   |
| Train / Val / Test     | 72% / 8% / 20%     |
| File                   | `dnabert_dataset.csv` |

**Label mapping:**
| Label ID | Species     |
|----------|-------------|
| 0        | Human       |
| 1        | Chimpanzee  |
| 2        | Jaguar      |

---

## Training Configuration

| Hyperparameter       | Value                           |
|----------------------|---------------------------------|
| Learning rate        | 1e-5                            |
| LR scheduler         | Cosine with warmup (10% warmup) |
| Batch size           | 4 (per step)                    |
| Gradient accumulation| 8 steps (effective batch = 32)  |
| Optimizer            | AdamW (weight_decay=0.01)       |
| Max epochs           | 10                              |
| Early stopping       | Patience = 3 (on val macro F1)  |
| Label smoothing      | 0.1                             |
| Class weights        | Human=1.0, Chimp=1.4, Jaguar=1.2 |
| Mixed precision      | FP16 (torch.cuda.amp)           |
| Gradient clipping    | Max norm = 1.0                  |

---

## Output Files

After training and evaluation, these files are generated:

| File                                  | Description                              | Size     |
|---------------------------------------|------------------------------------------|----------|
| `best_model_state.pt`                 | Fine-tuned model weights (PyTorch)       | ~468 MB  |
| `best_model/model.safetensors`        | Fine-tuned model (HuggingFace format)    | ~468 MB  |
| `base_model_zeroshot/model.safetensors`| Base model (untrained, for comparison)  | ~468 MB  |
| `tokenizer/`                          | Saved BPE tokenizer files                | ~170 KB  |
| `training_logs.json`                  | Per-epoch loss, accuracy, F1             | ~1.5 KB  |
| `evaluation_results.json`             | Test set metrics                         | ~2.5 KB  |
| `confusion_matrix.png`                | Test confusion matrix plot               | ~56 KB   |
| `attention_maps/saliency_sample_*.png`| 12 gradient saliency heatmaps            | ~50 KB each |
| `eval_report/evaluation_report.json`  | Full comparison report                   | ~2.3 KB  |
| `eval_report/confusion_finetuned.png` | Fine-tuned model confusion matrix        | ~55 KB   |
| `eval_report/confusion_base.png`      | Base model confusion matrix              | ~62 KB   |
| `eval_report/training_curves.png`     | Loss and accuracy curves over epochs     | ~153 KB  |

---

## Transferring the Project

### Via Google Drive (ZIP)

**Zipping and uploading to Google Drive will NOT lose any model weights or accuracy.**
Model weights are binary files — as long as the ZIP is not corrupted, everything works identically.

**To share:**
1. Make sure `dnabert2_output/` folder is included (it contains the trained weights)
2. ZIP the entire `DNA_SEQ` folder
3. Upload to Google Drive
4. Share the link

**Important:** The `.gitignore` excludes `.pt` and `.safetensors` files from Git (they're too large for GitHub), but they ARE included when you ZIP the folder manually.

### Total size estimate

| Component              | Size     |
|------------------------|----------|
| Model weights (3 copies) | ~1.4 GB |
| Dataset CSV            | ~7 MB    |
| Code + outputs         | ~1 MB    |
| **Total ZIP**          | **~800 MB** (compressed) |

---

## Troubleshooting

### "CUDA out of memory"
- Close other GPU applications (Chrome, games, etc.)
- Reduce `batch_size` from 4 to 2 in the Config class
- If using less than 4 GB VRAM, increase `accumulation_steps` to 16

### "config_class mismatch" / ValueError during model loading
- This is already handled by the monkey-patch in the code
- Make sure you're using `transformers==4.38.2`
- Do NOT upgrade transformers beyond 4.38.x without testing

### "UnicodeEncodeError" on Windows
- Run with: `$env:PYTHONIOENCODING="utf-8"; python script.py`
- Or set it permanently: System Settings → Environment Variables → add `PYTHONIOENCODING=utf-8`

### Model downloads fail / timeout
- The DNABERT-2 model (~468 MB) downloads from HuggingFace on first run
- Needs stable internet connection
- If behind a proxy: `set HTTPS_PROXY=http://your-proxy:port`
- Files are cached in `~/.cache/huggingface/` after first download

### Training is very slow on CPU
- Training on CPU takes 30+ hours instead of 3.5 hours
- Install PyTorch with CUDA support (see Setup Guide Step 4)
- Verify GPU is detected: `python -c "import torch; print(torch.cuda.is_available())"`

### "No module named 'triton'" on Windows
- Triton is optional (used for flash attention optimization)
- Install it: `pip install triton`
- Or ignore the warning — the model works without it

---

## License

This project uses the [DNABERT-2](https://huggingface.co/zhihan1996/DNABERT-2-117M) model, which is released under the MIT License by Zhihan Zhou et al.

## References

- Zhou, Z., et al. "DNABERT-2: Efficient Foundation Model and Benchmark for Multi-Species Genome." *ICLR 2024*.
- HuggingFace Model: [zhihan1996/DNABERT-2-117M](https://huggingface.co/zhihan1996/DNABERT-2-117M)
