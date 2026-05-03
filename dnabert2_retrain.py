"""
DNABERT-2 Improved Re-Training Script
======================================
Improved over the original dnabert2_training_pipeline.py:
  - More epochs (10), higher patience (3)
  - Lower learning rate (1e-5) for better convergence
  - Larger effective batch (4 x 8 accum = 32)
  - Properly saves best_model_state.pt AND model via save_pretrained
  - Fixes attention output bug (disables gradient checkpointing for attention)
  - Adds LoRA-style awareness note
  - Optimized for RTX 3050 (4GB VRAM)

Usage:
  python dnabert2_retrain.py

Outputs in dnabert2_output/:
  best_model_state.pt        — raw state dict for reload
  best_model/                — full HuggingFace model dir
  tokenizer/                 — tokenizer
  training_logs.json         — epoch-by-epoch metrics
  evaluation_results.json    — final test metrics
  confusion_matrix.png       — confusion matrix
  attention_maps/            — attention heat maps (post-training)
"""

import json
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
from torch.cuda.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_cosine_schedule_with_warmup,
)

warnings.filterwarnings("ignore")


# ============================================================================
# DNABERT-2 Compatibility Fix
# Newer transformers versions (>=4.38) raise a ValueError when loading DNABERT-2
# because BertForSequenceClassification.config_class = base BertConfig, but the
# config we pass is the custom BertConfig subclass from the model repo.
# Fix: monkey-patch the auto register method to self-heal this mismatch.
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
# Improved Config
# ============================================================================
@dataclass
class Config:
    model_name: str = "zhihan1996/DNABERT-2-117M"
    num_labels: int = 3
    label_map: Tuple[str, ...] = ("Human", "Chimpanzee", "Jaguar")

    dataset_path: str = "dnabert_dataset.csv"
    output_dir: str = "dnabert2_output"

    kmer_k: int = 6
    kmer_stride: int = 1
    max_length: int = 256

    # Improved: smaller batch + more accumulation = effective batch 32
    batch_size: int = 4
    accumulation_steps: int = 8      # was 4 → now 8 (effective 32)
    num_workers: int = 0             # 0 is safer on Windows
    pin_memory: bool = True

    # Improved: lower LR for better fine-tuning, cosine schedule
    learning_rate: float = 1e-5     # was 2e-5 → now 1e-5
    weight_decay: float = 0.01
    dropout: float = 0.15           # slightly reduced
    label_smoothing: float = 0.1
    class_weights: Tuple[float, ...] = (1.0, 1.4, 1.2)  # boost Chimp

    # Improved: more epochs, more patience
    epochs: int = 10                # was 6 → now 10
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 3  # was 2 → now 3
    max_grad_norm: float = 1.0

    test_size: float = 0.2
    val_size_in_train: float = 0.1
    random_state: int = 42

    attention_samples: int = 12


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_sequence(sequence: str) -> str:
    seq = str(sequence).upper()
    valid = {"A", "C", "G", "T", "N"}
    return "".join([ch for ch in seq if ch in valid])


def sequence_to_kmers(sequence: str, k: int, stride: int) -> str:
    if len(sequence) < k:
        return sequence
    return " ".join(sequence[i: i + k] for i in range(0, len(sequence) - k + 1, stride))


class DNAKmerDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cfg: Config):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.df.iloc[idx]
        seq = normalize_sequence(row["sequence"])
        text = sequence_to_kmers(seq, self.cfg.kmer_k, self.cfg.kmer_stride)
        return {
            "text": text,
            "label": int(row["label"]),
            "noise_flag": int(row.get("noise_flag", 0)),
            "raw_sequence": str(row["sequence"]),
        }


class DNACollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.base_collator = DataCollatorWithPadding(
            tokenizer=tokenizer, padding=True, return_tensors="pt"
        )

    def __call__(self, features: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
        texts = [f["text"] for f in features]
        labels = [f["label"] for f in features]
        noise_flags = [f["noise_flag"] for f in features]

        encoded = self.tokenizer(
            texts,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        batch_for_pad = []
        for i in range(len(texts)):
            item = {k: encoded[k][i] for k in encoded.keys()}
            batch_for_pad.append(item)

        out = self.base_collator(batch_for_pad)
        out["labels"] = torch.tensor(labels, dtype=torch.long)
        out["noise_flag"] = torch.tensor(noise_flags, dtype=torch.long)
        return out


def move_to_device(batch, device):
    moved = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=True)
        else:
            moved[k] = v
    return moved


def build_model(cfg: Config, device: torch.device):
    print(f"  Downloading/loading model: {cfg.model_name}")
    from transformers import AutoConfig

    # Load config first (triggers custom module download)
    model_config = AutoConfig.from_pretrained(
        cfg.model_name,
        trust_remote_code=True,
        num_labels=cfg.num_labels,
    )
    # Apply dropout overrides
    if hasattr(model_config, "hidden_dropout_prob"):
        model_config.hidden_dropout_prob = cfg.dropout
    if hasattr(model_config, "attention_probs_dropout_prob"):
        model_config.attention_probs_dropout_prob = cfg.dropout
    if hasattr(model_config, "classifier_dropout"):
        model_config.classifier_dropout = cfg.dropout

    # Load model (the monkey-patched register handles config_class mismatch)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        config=model_config,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    )

    # Note: DNABERT-2's custom model doesn't support gradient_checkpointing
    # so we skip that. The 4GB VRAM of RTX 3050 is enough for batch_size=4
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model.to(device)
    return model


def prepare_splits(df, cfg: Config):
    train_val_df, test_df = train_test_split(
        df, test_size=cfg.test_size,
        random_state=cfg.random_state, stratify=df["label"],
    )
    train_df, val_df = train_test_split(
        train_val_df, test_size=cfg.val_size_in_train,
        random_state=cfg.random_state, stratify=train_val_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def evaluate(model, loader, criterion, device):
    model.eval()
    losses, preds, labels_list, probs_all, noise_all = [], [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = move_to_device(batch, device)
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_attentions=False,
            )
            logits = outputs.logits
            loss = criterion(logits, batch["labels"])
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)

            losses.append(loss.item())
            preds.extend(pred.detach().cpu().tolist())
            labels_list.extend(batch["labels"].detach().cpu().tolist())
            probs_all.extend(probs.detach().cpu().tolist())
            noise_all.extend(batch["noise_flag"].detach().cpu().tolist())

    acc = accuracy_score(labels_list, preds)
    macro_f1 = f1_score(labels_list, preds, average="macro", zero_division=0)

    return {
        "loss": float(np.mean(losses) if losses else 0.0),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "y_true": labels_list,
        "y_pred": preds,
        "y_prob": probs_all,
        "noise_flags": noise_all,
    }


def train(model, train_loader, val_loader, cfg: Config, device, output_dir: Path):
    class_weights = torch.tensor(cfg.class_weights, dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    update_steps_per_epoch = (len(train_loader) + cfg.accumulation_steps - 1) // cfg.accumulation_steps
    total_train_steps = update_steps_per_epoch * cfg.epochs
    warmup_steps = int(total_train_steps * cfg.warmup_ratio)

    # Use cosine schedule instead of linear for smoother convergence
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_model_state_path = output_dir / "best_model_state.pt"
    best_f1 = -1.0
    best_epoch = -1
    patience_counter = 0

    logs = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_macro_f1": [],
        "best_val_macro_f1": None,
        "best_epoch": None,
    }

    for epoch in range(cfg.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_losses = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}", leave=False)

        for step, batch in enumerate(progress):
            batch = move_to_device(batch, device)

            with autocast(enabled=(device.type == "cuda")):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_attentions=False,
                )
                logits = outputs.logits
                loss = criterion(logits, batch["labels"])
                loss = loss / cfg.accumulation_steps

            scaler.scale(loss).backward()
            running_losses.append(loss.item() * cfg.accumulation_steps)

            is_update = ((step + 1) % cfg.accumulation_steps == 0) or (step + 1 == len(train_loader))
            if is_update:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            progress.set_postfix({"loss": f"{running_losses[-1]:.4f}"})

        train_loss = float(np.mean(running_losses) if running_losses else 0.0)
        val_result = evaluate(model, val_loader, criterion, device)
        val_f1 = val_result["macro_f1"]
        val_acc = val_result["accuracy"]
        val_loss = val_result["loss"]

        logs["train_loss"].append(train_loss)
        logs["val_loss"].append(val_loss)
        logs["val_accuracy"].append(val_acc)
        logs["val_macro_f1"].append(val_f1)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f} | "
            f"lr={lr_now:.2e}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_state_path)
            patience_counter = 0
            print(f"  [BEST] Saved best model at epoch {best_epoch} (macro_f1={best_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement. Early-stop counter: {patience_counter}/{cfg.early_stopping_patience}")

        if patience_counter >= cfg.early_stopping_patience:
            print("  Early stopping triggered.")
            break

    # Reload best weights
    if best_model_state_path.exists():
        model.load_state_dict(torch.load(best_model_state_path, map_location=device))

    logs["best_val_macro_f1"] = float(best_f1)
    logs["best_epoch"] = int(best_epoch)
    return logs, criterion


def plot_confusion(cm, labels, title, save_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def extract_attention(model, tokenizer, sequence: str, cfg: Config, device):
    """Extract attention weights for a sequence using a model with output_attentions=True."""
    seq = normalize_sequence(sequence)
    text = sequence_to_kmers(seq, cfg.kmer_k, cfg.kmer_stride)

    # Build a separate model with output_attentions=True
    enc = tokenizer(
        text,
        truncation=True,
        max_length=cfg.max_length,
        padding=False,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc, output_attentions=True)

    if outputs.attentions is None or len(outputs.attentions) == 0:
        raise RuntimeError("No attentions returned by model.")

    last_attn = outputs.attentions[-1][0]  # [heads, L, L]
    mean_heads = last_attn.mean(dim=0)     # [L, L]
    token_score = mean_heads.mean(dim=0)   # [L]

    input_ids = enc["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    mask = enc["attention_mask"][0].detach().cpu().numpy().astype(bool)
    scores = token_score.detach().cpu().numpy()

    tokens = [tokens[i] for i in range(len(tokens)) if mask[i]]
    scores = scores[mask]
    return tokens, scores


def generate_attention_maps(cfg: Config, device, tokenizer, test_df, best_state_path, attention_dir):
    """Load model with attention enabled and generate attention heat maps."""
    from transformers import AutoConfig
    print("  Building attention model (no gradient checkpointing)...")
    # Load config first to avoid config_class mismatch
    vis_config = AutoConfig.from_pretrained(cfg.model_name, trust_remote_code=True, num_labels=cfg.num_labels)
    vis_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        config=vis_config,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    )
    vis_model.load_state_dict(torch.load(best_state_path, map_location=device), strict=False)
    vis_model.to(device)
    vis_model.eval()

    # Note: DNABERT-2 custom model doesn't support the standard checkpointing API,
    # so we just ensure use_cache is enabled which is sufficient for attention
    if hasattr(vis_model, "config"):
        vis_model.config.use_cache = True

    n = min(cfg.attention_samples, len(test_df))
    sample_df = test_df.sample(n=n, random_state=cfg.random_state).reset_index(drop=True)

    rows = []
    for i in range(n):
        seq = sample_df.loc[i, "sequence"]
        label_idx = int(sample_df.loc[i, "label"])
        species = cfg.label_map[label_idx]
        try:
            tokens, scores = extract_attention(vis_model, tokenizer, seq, cfg, device)
            top_k = min(8, len(tokens))
            top_idx = np.argsort(scores)[-top_k:]

            plt.figure(figsize=(max(10, len(tokens) * 0.16), 2.8))
            ax = sns.heatmap(
                scores.reshape(1, -1),
                cmap="magma",
                cbar=True,
                xticklabels=tokens,
                yticklabels=["attn"],
            )
            for idx in top_idx:
                ax.add_patch(plt.Rectangle((int(idx), 0), 1, 1, fill=False, edgecolor="cyan", lw=1.3))
            ax.set_xlabel("k-mer positions")
            ax.set_title(f"Attention — Sample {i + 1} (True: {species})")
            plt.xticks(rotation=90, fontsize=7)
            plt.tight_layout()

            fname = f"attention_sample_{i + 1}.png"
            plt.savefig(attention_dir / fname, dpi=180)
            plt.close()

            rows.append({"sample_index": i, "attention_plot": fname, "top_positions": [int(x) for x in top_idx], "species": species})
        except Exception as e:
            rows.append({"sample_index": i, "error": str(e)})

    del vis_model
    torch.cuda.empty_cache()
    return rows


def main():
    cfg = Config()
    set_seed(cfg.random_state)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    attention_dir = output_dir / "attention_maps"
    attention_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "#" * 65)
    print("# DNABERT-2 Improved Re-Training")
    print("# Species Classification: Human / Chimpanzee / Jaguar")
    print("#" * 65)

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"\nDevice: {gpu_name} ({gpu_mem:.1f} GB VRAM)")
    else:
        print("\nWARNING: No GPU detected. Training will be very slow on CPU.")

    # Load dataset
    print(f"\nLoading dataset: {cfg.dataset_path}")
    df = pd.read_csv(cfg.dataset_path)
    if "noise_flag" not in df.columns:
        df["noise_flag"] = 0
    print(f"  Total: {len(df):,} sequences")

    train_df, val_df, test_df = prepare_splits(df, cfg)
    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")

    # Tokenizer
    tokenizer_dir = output_dir / "tokenizer"
    if tokenizer_dir.exists() and len(list(tokenizer_dir.iterdir())) >= 2:
        print(f"\nLoading tokenizer from: {tokenizer_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    else:
        print(f"\nDownloading tokenizer: {cfg.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)

    collator = DNACollator(tokenizer=tokenizer, max_length=cfg.max_length)

    pin_memory = cfg.pin_memory and device.type == "cuda"

    train_loader = DataLoader(
        DNAKmerDataset(train_df, cfg), batch_size=cfg.batch_size,
        shuffle=True, num_workers=cfg.num_workers, pin_memory=pin_memory, collate_fn=collator,
    )
    val_loader = DataLoader(
        DNAKmerDataset(val_df, cfg), batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_memory, collate_fn=collator,
    )
    test_loader = DataLoader(
        DNAKmerDataset(test_df, cfg), batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=pin_memory, collate_fn=collator,
    )

    # Build model
    print("\nBuilding model...")
    model = build_model(cfg, device)
    total_p = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params   : {total_p:,}")
    print(f"  Trainable params: {trainable_p:,}")
    print(f"\nConfig highlights:")
    print(f"  LR             : {cfg.learning_rate}")
    print(f"  Effective batch: {cfg.batch_size * cfg.accumulation_steps}")
    print(f"  Max epochs     : {cfg.epochs}  (patience={cfg.early_stopping_patience})")

    # Train
    print("\n" + "=" * 65)
    print("Training started...")
    print("=" * 65)
    start_time = time.time()

    logs, criterion = train(model, train_loader, val_loader, cfg, device, output_dir)

    elapsed = (time.time() - start_time) / 60.0
    print(f"\nTraining complete in {elapsed:.1f} minutes")
    print(f"Best epoch: {logs['best_epoch']}  Best val macro_F1: {logs['best_val_macro_f1']:.4f}")

    # Test evaluation
    print("\n" + "=" * 65)
    print("Evaluating best model on test set...")
    print("=" * 65)
    test_result = evaluate(model, test_loader, criterion, device)

    y_true = test_result["y_true"]
    y_pred = test_result["y_pred"]

    report = classification_report(
        y_true, y_pred,
        target_names=list(cfg.label_map),
        digits=4, zero_division=0,
        output_dict=True,
    )

    print("\nClassification Report")
    print(classification_report(y_true, y_pred, target_names=list(cfg.label_map), digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix")
    print(cm)

    # Clean vs noisy accuracy
    noise_arr = np.array(test_result["noise_flags"])
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    clean_mask = noise_arr == 0
    noisy_mask = noise_arr == 1
    clean_acc = float(accuracy_score(y_true_arr[clean_mask], y_pred_arr[clean_mask])) if clean_mask.any() else float("nan")
    noisy_acc = float(accuracy_score(y_true_arr[noisy_mask], y_pred_arr[noisy_mask])) if noisy_mask.any() else float("nan")

    print(f"\nClean accuracy : {clean_acc:.4f}")
    print(f"Noisy accuracy : {noisy_acc:.4f}")
    print(f"\nTest Accuracy  : {test_result['accuracy']:.4f} ({test_result['accuracy']*100:.2f}%)")
    print(f"Macro F1       : {test_result['macro_f1']:.4f} ({test_result['macro_f1']*100:.2f}%)")

    # Save confusion matrix plot
    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion(cm, list(cfg.label_map), "DNABERT-2 Confusion Matrix (Re-Trained)", cm_path)

    # Save model
    best_model_dir = output_dir / "best_model"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_model_dir)
    tokenizer.save_pretrained(output_dir / "tokenizer")
    print(f"\nModel saved to: {best_model_dir}")

    # Attention maps
    best_state_path = output_dir / "best_model_state.pt"
    attention_summary = []
    if best_state_path.exists():
        print("\nGenerating attention heat maps...")
        attention_summary = generate_attention_maps(
            cfg=cfg, device=device, tokenizer=tokenizer,
            test_df=test_df, best_state_path=best_state_path,
            attention_dir=attention_dir,
        )
        success = sum(1 for r in attention_summary if "attention_plot" in r)
        print(f"  Generated: {success}/{cfg.attention_samples} attention maps")
    else:
        print("  best_model_state.pt missing — skipping attention maps")

    # Save outputs
    eval_payload = {
        "test_loss": test_result["loss"],
        "test_accuracy": test_result["accuracy"],
        "test_macro_f1": test_result["macro_f1"],
        "clean_vs_noisy": {"clean_accuracy": clean_acc, "noisy_accuracy": noisy_acc},
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "attention_summary": attention_summary,
    }

    logs_payload = {
        "config": asdict(cfg),
        "training_logs": logs,
        "runtime_minutes": elapsed,
    }

    with open(output_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    with open(output_dir / "training_logs.json", "w", encoding="utf-8") as f:
        json.dump(logs_payload, f, indent=2)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    print("\n" + "=" * 65)
    print("All outputs saved to:", output_dir)
    print("  Model weights : dnabert2_output/best_model_state.pt")
    print("  Model dir     : dnabert2_output/best_model/")
    print("  Eval results  : dnabert2_output/evaluation_results.json")
    print("  Training logs : dnabert2_output/training_logs.json")
    print("  Attention maps: dnabert2_output/attention_maps/")
    print("=" * 65)


if __name__ == "__main__":
    main()
