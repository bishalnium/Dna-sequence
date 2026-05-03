"""
DNA Species Classification — Comprehensive Evaluation Script
============================================================
Tests:
  1. Fine-tuned DNABERT-2 model (from dnabert2_output/best_model)
  2. Base (zero-shot) DNABERT-2-117M model from HuggingFace

Reports accuracy, F1, confusion matrix, and attention visualizations
for both models side by side.

Usage:
  python run_evaluation.py

Requirements:
  pip install transformers einops torch pandas scikit-learn seaborn matplotlib tqdm
"""

import json
import os
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

warnings.filterwarnings("ignore")


# ============================================================================
# DNABERT-2 Compatibility Fix (transformers >= 4.38)
# ============================================================================
def _patch_auto_register_for_dnabert():
    import transformers.models.auto.auto_factory as _af
    _orig = _af._BaseAutoModelClass.__dict__["register"]

    def _fixed_register(cls, config_class, model_class, exist_ok=False):
        try:
            _orig.__func__(cls, config_class, model_class, exist_ok=exist_ok)
        except ValueError as _e:
            if "config_class" in str(_e):
                model_class.config_class = config_class
                _orig.__func__(cls, config_class, model_class, exist_ok=True)
            else:
                raise

    _af._BaseAutoModelClass.register = classmethod(_fixed_register)


_patch_auto_register_for_dnabert()

# ============================================================================
# Config
# ============================================================================
LABEL_MAP = ["Human", "Chimpanzee", "Jaguar"]
NUM_LABELS = 3
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
DATASET_PATH = "dnabert_dataset.csv"
OUTPUT_DIR = Path("dnabert2_output")
EVAL_DIR = OUTPUT_DIR / "eval_report"
EVAL_DIR.mkdir(parents=True, exist_ok=True)

KMER_K = 6
KMER_STRIDE = 1
MAX_LENGTH = 256
BATCH_SIZE = 8
RANDOM_STATE = 42
TEST_SIZE = 0.2


# ============================================================================
# Helpers
# ============================================================================
def normalize_sequence(sequence: str) -> str:
    seq = str(sequence).upper()
    valid = {"A", "C", "G", "T", "N"}
    return "".join([ch for ch in seq if ch in valid])


def sequence_to_kmers(sequence: str, k: int, stride: int) -> str:
    if len(sequence) < k:
        return sequence
    return " ".join(sequence[i: i + k] for i in range(0, len(sequence) - k + 1, stride))


class DNADataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seq = normalize_sequence(row["sequence"])
        text = sequence_to_kmers(seq, KMER_K, KMER_STRIDE)
        return {
            "text": text,
            "label": int(row["label"]),
            "noise_flag": int(row.get("noise_flag", 0)),
        }


def collate_fn(tokenizer, max_length):
    def _collate(features):
        texts = [f["text"] for f in features]
        labels = [f["label"] for f in features]
        noise_flags = [f["noise_flag"] for f in features]
        encoded = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        encoded["noise_flag"] = torch.tensor(noise_flags, dtype=torch.long)
        return encoded
    return _collate


def evaluate_model(model, loader, device, label_names):
    """Run full evaluation loop. Returns dict of metrics."""
    model.eval()
    all_preds, all_labels, all_probs, all_noise = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            labels = batch.pop("labels").to(device)
            noise_flags = batch.pop("noise_flag")
            batch = {k: v.to(device) for k, v in batch.items()}

            outputs = model(**batch, output_attentions=False)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_probs.extend(probs.cpu().tolist())
            all_noise.extend(noise_flags.tolist())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    report = classification_report(
        all_labels, all_preds,
        target_names=label_names,
        digits=4, zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(all_labels, all_preds)

    noise_arr = np.array(all_noise)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    clean_mask = noise_arr == 0
    noisy_mask = noise_arr == 1
    clean_acc = float(accuracy_score(y_true[clean_mask], y_pred[clean_mask])) if clean_mask.any() else float("nan")
    noisy_acc = float(accuracy_score(y_true[noisy_mask], y_pred[noisy_mask])) if noisy_mask.any() else float("nan")

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "clean_accuracy": clean_acc,
        "noisy_accuracy": noisy_acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "y_true": all_labels,
        "y_pred": all_preds,
    }


def plot_confusion(cm, labels, title, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_training_curves(training_log_path: Path, save_path: Path):
    """Plot training curves from saved training_logs.json."""
    if not training_log_path.exists():
        print("  No training_logs.json found — skipping training curve plot.")
        return

    with open(training_log_path) as f:
        data = json.load(f)

    logs = data.get("training_logs", {})
    train_loss = logs.get("train_loss", [])
    val_loss = logs.get("val_loss", [])
    val_acc = logs.get("val_accuracy", [])
    val_f1 = logs.get("val_macro_f1", [])
    best_epoch = logs.get("best_epoch", None)

    epochs = list(range(1, len(train_loss) + 1))
    if not epochs:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, "b-o", label="Train Loss")
    axes[0].plot(epochs, val_loss, "r-o", label="Val Loss")
    if best_epoch:
        axes[0].axvline(best_epoch, color="green", linestyle="--", label=f"Best Epoch {best_epoch}")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, val_acc, "g-o", label="Val Accuracy")
    axes[1].plot(epochs, val_f1, "m-o", label="Val Macro F1")
    if best_epoch:
        axes[1].axvline(best_epoch, color="orange", linestyle="--", label=f"Best Epoch {best_epoch}")
    axes[1].set_title("Validation Accuracy & F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.suptitle("DNABERT-2 Fine-tuning Training Curves", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()
    print(f"  Saved: {save_path}")


def print_banner(text):
    print("\n" + "=" * 65)
    print(f"  {text}")
    print("=" * 65)


# ============================================================================
# Main
# ============================================================================
def main():
    print_banner("DNA Species Classifier — Comprehensive Evaluation")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\nDevice: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        print(f"\nDevice: CPU  (NOTE: GPU recommended)")

    # -------------------------------------------------------------------------
    # 1. Load dataset
    # -------------------------------------------------------------------------
    print_banner("Step 1: Loading Dataset")
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset not found at '{DATASET_PATH}'")
        sys.exit(1)

    df = pd.read_csv(DATASET_PATH)
    if "noise_flag" not in df.columns:
        df["noise_flag"] = 0

    print(f"  Total sequences: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Class distribution:")
    for sp, count in df.groupby("species").size().items():
        print(f"    {sp}: {count:,}")

    # Split — same split as training (stratified)
    train_val_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["label"]
    )
    print(f"\n  Test set size: {len(test_df):,} sequences")

    # -------------------------------------------------------------------------
    # 2. Plot training curves from existing logs
    # -------------------------------------------------------------------------
    print_banner("Step 2: Plotting Training Curves")
    plot_training_curves(
        OUTPUT_DIR / "training_logs.json",
        EVAL_DIR / "training_curves.png",
    )

    # -------------------------------------------------------------------------
    # 3. Load tokenizer
    # -------------------------------------------------------------------------
    print_banner("Step 3: Loading Tokenizer")
    tokenizer_path = OUTPUT_DIR / "tokenizer"
    if tokenizer_path.exists():
        print(f"  Loading from saved tokenizer: {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)
    else:
        print(f"  Downloading tokenizer from HuggingFace: {MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    print("  Tokenizer loaded OK")

    # Build test DataLoader
    test_ds = DNADataset(test_df)
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn(tokenizer, MAX_LENGTH),
    )

    results = {}

    # -------------------------------------------------------------------------
    # 4. Evaluate fine-tuned model (if weights exist)
    # -------------------------------------------------------------------------
    print_banner("Step 4: Fine-Tuned DNABERT-2 Evaluation")

    best_state_path = OUTPUT_DIR / "best_model_state.pt"
    saved_model_dir = OUTPUT_DIR / "best_model"

    finetuned_loaded = False

    if best_state_path.exists():
        print(f"  Loading fine-tuned weights from: {best_state_path}")
        from transformers import AutoConfig
        ft_config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True, num_labels=NUM_LABELS)
        ft_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            config=ft_config,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        ).to(device)
        state = torch.load(best_state_path, map_location=device)
        ft_model.load_state_dict(state, strict=False)
        finetuned_loaded = True
    elif saved_model_dir.exists() and len(list(saved_model_dir.glob("*.bin"))) > 0:
        print(f"  Loading fine-tuned model from directory: {saved_model_dir}")
        from transformers import AutoConfig
        ft_config = AutoConfig.from_pretrained(str(saved_model_dir), trust_remote_code=True, num_labels=NUM_LABELS)
        ft_model = AutoModelForSequenceClassification.from_pretrained(
            str(saved_model_dir),
            config=ft_config,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        ).to(device)
        finetuned_loaded = True
    elif saved_model_dir.exists() and len(list(saved_model_dir.glob("*.safetensors"))) > 0:
        print(f"  Loading fine-tuned model (safetensors) from: {saved_model_dir}")
        from transformers import AutoConfig
        ft_config = AutoConfig.from_pretrained(str(saved_model_dir), trust_remote_code=True, num_labels=NUM_LABELS)
        ft_model = AutoModelForSequenceClassification.from_pretrained(
            str(saved_model_dir),
            config=ft_config,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        ).to(device)
        finetuned_loaded = True
    else:
        print("\n  [!] WARNING: Fine-tuned model weights NOT found!")
        print("      best_model_state.pt — MISSING")
        print("      best_model/*.bin     — MISSING")
        print("      best_model/*.safetensors — MISSING")
        print()
        print("  This means the previous training run did NOT save model weights.")
        print("  The model needs to be RE-TRAINED. Run: python dnabert2_retrain.py")
        print()
        print("  Loading previous evaluation results from saved JSON instead...")

        prev_eval = OUTPUT_DIR / "evaluation_results.json"
        if prev_eval.exists():
            with open(prev_eval) as f:
                prev = json.load(f)
            print("\n  [PREVIOUS RUN RESULTS — from evaluation_results.json]")
            print(f"  Test Accuracy   : {prev['test_accuracy']:.4f} ({prev['test_accuracy']*100:.2f}%)")
            print(f"  Macro F1        : {prev['test_macro_f1']:.4f} ({prev['test_macro_f1']*100:.2f}%)")
            print(f"  Clean Accuracy  : {prev['clean_vs_noisy']['clean_accuracy']:.4f}")
            print(f"  Noisy Accuracy  : {prev['clean_vs_noisy']['noisy_accuracy']:.4f}")
            print("\n  Per-class metrics:")
            for cls in LABEL_MAP:
                rpt = prev["classification_report"].get(cls, {})
                print(f"    {cls:12s} — P: {rpt.get('precision',0):.4f}  R: {rpt.get('recall',0):.4f}  F1: {rpt.get('f1-score',0):.4f}")

            cm_data = np.array(prev["confusion_matrix"])
            plot_confusion(cm_data, LABEL_MAP, "Fine-tuned Model Confusion Matrix (Previous Run)", EVAL_DIR / "confusion_finetuned.png")
            results["finetuned_previous"] = prev

    if finetuned_loaded:
        print("  Running inference on test set...")
        ft_results = evaluate_model(ft_model, test_loader, device, LABEL_MAP)
        results["finetuned"] = {
            "accuracy": ft_results["accuracy"],
            "macro_f1": ft_results["macro_f1"],
            "clean_accuracy": ft_results["clean_accuracy"],
            "noisy_accuracy": ft_results["noisy_accuracy"],
            "classification_report": ft_results["classification_report"],
        }

        print(f"\n  [FINE-TUNED MODEL RESULTS]")
        print(f"  Test Accuracy   : {ft_results['accuracy']:.4f} ({ft_results['accuracy']*100:.2f}%)")
        print(f"  Macro F1        : {ft_results['macro_f1']:.4f} ({ft_results['macro_f1']*100:.2f}%)")
        print(f"  Clean Accuracy  : {ft_results['clean_accuracy']:.4f}")
        print(f"  Noisy Accuracy  : {ft_results['noisy_accuracy']:.4f}")
        print("\n  Per-class:")
        for cls in LABEL_MAP:
            rpt = ft_results["classification_report"].get(cls, {})
            print(f"    {cls:12s} — P: {rpt.get('precision',0):.4f}  R: {rpt.get('recall',0):.4f}  F1: {rpt.get('f1-score',0):.4f}")

        cm = ft_results["confusion_matrix"]
        plot_confusion(cm, LABEL_MAP, "Fine-tuned DNABERT-2 Confusion Matrix", EVAL_DIR / "confusion_finetuned.png")
        del ft_model
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 5. Evaluate base (pre-trained, zero-shot) DNABERT-2
    # -------------------------------------------------------------------------
    print_banner("Step 5: Base (Pre-trained) DNABERT-2 Evaluation (Zero-Shot)")
    print(f"  Downloading base model from HuggingFace: {MODEL_NAME}")
    print("  (This will use pretrained weights, NOT fine-tuned on our data)")

    try:
        from transformers import AutoConfig
        base_config = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True)
        base_config.num_labels = NUM_LABELS
        base_model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            config=base_config,
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        ).to(device)
        base_model.eval()

        print("  Running inference on test set (zero-shot / random classifier head)...")
        base_results = evaluate_model(base_model, test_loader, device, LABEL_MAP)
        results["base_pretrained"] = {
            "accuracy": base_results["accuracy"],
            "macro_f1": base_results["macro_f1"],
            "clean_accuracy": base_results["clean_accuracy"],
            "noisy_accuracy": base_results["noisy_accuracy"],
            "classification_report": base_results["classification_report"],
        }

        print(f"\n  [BASE (ZERO-SHOT) DNABERT-2 RESULTS]")
        print(f"  Test Accuracy   : {base_results['accuracy']:.4f} ({base_results['accuracy']*100:.2f}%)")
        print(f"  Macro F1        : {base_results['macro_f1']:.4f}")
        print(f"  (Note: ~33% is random chance for 3 classes)")
        print("\n  Per-class:")
        for cls in LABEL_MAP:
            rpt = base_results["classification_report"].get(cls, {})
            print(f"    {cls:12s} — P: {rpt.get('precision',0):.4f}  R: {rpt.get('recall',0):.4f}  F1: {rpt.get('f1-score',0):.4f}")

        cm = base_results["confusion_matrix"]
        plot_confusion(cm, LABEL_MAP, "Base DNABERT-2 (Zero-Shot) Confusion Matrix", EVAL_DIR / "confusion_base.png")

        del base_model
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  [ERROR] Could not load base model: {e}")
        print("  Check internet connection and transformers installation.")

    # -------------------------------------------------------------------------
    # 6. Summary comparison
    # -------------------------------------------------------------------------
    print_banner("Step 6: Summary Comparison")

    ft_acc = results.get("finetuned", {}).get("accuracy") or results.get("finetuned_previous", {}).get("test_accuracy")
    ft_f1 = results.get("finetuned", {}).get("macro_f1") or results.get("finetuned_previous", {}).get("test_macro_f1")
    base_acc = results.get("base_pretrained", {}).get("accuracy")
    base_f1 = results.get("base_pretrained", {}).get("macro_f1")

    print(f"\n  {'Model':<30} {'Accuracy':>10} {'Macro F1':>10}")
    print(f"  {'-'*52}")
    if ft_acc is not None:
        print(f"  {'Fine-tuned DNABERT-2':<30} {ft_acc*100:>9.2f}% {ft_f1*100:>9.2f}%")
    if base_acc is not None:
        print(f"  {'Base DNABERT-2 (Zero-Shot)':<30} {base_acc*100:>9.2f}% {base_f1*100:>9.2f}%")
    print(f"  {'Random Baseline (3 classes)':<30} {'33.33%':>10} {'33.33%':>10}")

    if ft_acc and ft_acc < 0.85:
        print("\n  [RECOMMENDATION] Fine-tuned model accuracy is below 85%.")
        print("  Run: python dnabert2_retrain.py")
        print("  This will re-train with improved hyperparameters.")

    # -------------------------------------------------------------------------
    # 7. Save report
    # -------------------------------------------------------------------------
    report_path = EVAL_DIR / "evaluation_report.json"
    with open(report_path, "w") as f:
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.float64, np.float32)):
                return float(obj)
            raise TypeError
        json.dump(results, f, indent=2, default=convert)

    print(f"\n  Full report saved to: {report_path}")
    print(f"  Plots saved to: {EVAL_DIR}/")
    print_banner("Evaluation Complete!")


if __name__ == "__main__":
    main()
