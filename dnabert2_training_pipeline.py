"""
DNABERT-2 Memory-Optimized Training Pipeline
===========================================
Targets stable training on <= 8GB VRAM with:
- Small batch + gradient accumulation
- AMP mixed precision
- Gradient checkpointing
- Dynamic padding
- Post-training attention visualization only
"""

import json
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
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
    get_linear_schedule_with_warmup,
)

warnings.filterwarnings("ignore")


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

    batch_size: int = 4
    accumulation_steps: int = 4
    num_workers: int = 2
    pin_memory: bool = True

    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    dropout: float = 0.2
    label_smoothing: float = 0.1
    class_weights: Tuple[float, ...] = (1.0, 1.3, 1.3)

    epochs: int = 6
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 2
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
    return " ".join(sequence[i : i + k] for i in range(0, len(sequence) - k + 1, stride))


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
        item = {
            "text": text,
            "label": int(row["label"]),
            "noise_flag": int(row.get("noise_flag", 0)),
            "raw_sequence": str(row["sequence"]),
        }
        return item


class DNACollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.base_collator = DataCollatorWithPadding(tokenizer=tokenizer, padding=True, return_tensors="pt")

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


def move_batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    moved = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            moved[k] = v.to(device, non_blocking=True)
        else:
            moved[k] = v
    return moved


def compute_logits(outputs) -> torch.Tensor:
    if hasattr(outputs, "logits"):
        return outputs.logits
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        return outputs[0]
    raise RuntimeError("Unable to extract logits from model outputs.")


def build_model(cfg: Config, device: torch.device):
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        trust_remote_code=True,
        output_attentions=False,
        hidden_dropout_prob=cfg.dropout,
        attention_probs_dropout_prob=cfg.dropout,
        classifier_dropout=cfg.dropout,
    )

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model.to(device)
    return model


def prepare_splits(df: pd.DataFrame, cfg: Config):
    train_val_df, test_df = train_test_split(
        df,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=df["label"],
    )

    train_df, val_df = train_test_split(
        train_val_df,
        test_size=cfg.val_size_in_train,
        random_state=cfg.random_state,
        stratify=train_val_df["label"],
    )

    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def evaluate(
    model,
    loader: DataLoader,
    criterion,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()
    losses = []
    preds = []
    labels = []
    probs_all = []
    noise_all = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = move_batch_to_device(batch, device)

            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                output_attentions=False,
            )
            logits = compute_logits(outputs)

            loss = criterion(logits, batch["labels"])
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1)

            losses.append(loss.item())
            preds.extend(pred.detach().cpu().tolist())
            labels.extend(batch["labels"].detach().cpu().tolist())
            probs_all.extend(probs.detach().cpu().tolist())
            noise_all.extend(batch["noise_flag"].detach().cpu().tolist())

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

    return {
        "loss": float(np.mean(losses) if losses else 0.0),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "y_true": labels,
        "y_pred": preds,
        "y_prob": probs_all,
        "noise_flags": noise_all,
    }


def train(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Config,
    device: torch.device,
    output_dir: Path,
) -> Dict[str, object]:
    class_weights = torch.tensor(cfg.class_weights, dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    update_steps_per_epoch = (len(train_loader) + cfg.accumulation_steps - 1) // cfg.accumulation_steps
    total_train_steps = update_steps_per_epoch * cfg.epochs
    warmup_steps = int(total_train_steps * cfg.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    scaler = GradScaler(enabled=(device.type == "cuda"))

    best_model_path = output_dir / "best_model_state.pt"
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
            batch = move_batch_to_device(batch, device)

            with autocast(enabled=(device.type == "cuda")):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_attentions=False,
                )
                logits = compute_logits(outputs)
                loss = criterion(logits, batch["labels"])
                loss = loss / cfg.accumulation_steps

            scaler.scale(loss).backward()
            running_losses.append(loss.item() * cfg.accumulation_steps)

            is_update_step = ((step + 1) % cfg.accumulation_steps == 0) or (step + 1 == len(train_loader))
            if is_update_step:
                scaler.unscale_(optimizer)
                clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            progress.set_postfix({"loss": f"{running_losses[-1]:.4f}"})

        train_loss = float(np.mean(running_losses) if running_losses else 0.0)

        val_result = evaluate(model, val_loader, criterion, device)
        val_loss = val_result["loss"]
        val_acc = val_result["accuracy"]
        val_f1 = val_result["macro_f1"]

        logs["train_loss"].append(train_loss)
        logs["val_loss"].append(val_loss)
        logs["val_accuracy"].append(val_acc)
        logs["val_macro_f1"].append(val_f1)

        print(
            f"Epoch {epoch + 1:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_macro_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch + 1
            torch.save(model.state_dict(), best_model_path)
            patience_counter = 0
            print(f"  Saved best model at epoch {best_epoch} (macro_f1={best_f1:.4f})")
        else:
            patience_counter += 1
            print(f"  No improvement. Early-stop counter: {patience_counter}/{cfg.early_stopping_patience}")

        if patience_counter >= cfg.early_stopping_patience:
            print("  Early stopping triggered.")
            break

    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    logs["best_val_macro_f1"] = float(best_f1)
    logs["best_epoch"] = int(best_epoch)
    return logs


def clean_noisy_accuracy(y_true: List[int], y_pred: List[int], noise_flags: List[int]) -> Dict[str, float]:
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    noise_arr = np.array(noise_flags)

    clean_mask = noise_arr == 0
    noisy_mask = noise_arr == 1

    clean_acc = accuracy_score(y_true_arr[clean_mask], y_pred_arr[clean_mask]) if clean_mask.any() else float("nan")
    noisy_acc = accuracy_score(y_true_arr[noisy_mask], y_pred_arr[noisy_mask]) if noisy_mask.any() else float("nan")

    return {
        "clean_accuracy": float(clean_acc),
        "noisy_accuracy": float(noisy_acc),
    }


def plot_confusion(cm: np.ndarray, labels: List[str], save_path: Path) -> None:
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()


def extract_attention_for_sequence(
    model,
    tokenizer,
    sequence: str,
    cfg: Config,
    device: torch.device,
) -> Tuple[List[str], np.ndarray]:
    seq = normalize_sequence(sequence)
    text = sequence_to_kmers(seq, cfg.kmer_k, cfg.kmer_stride)

    enc = tokenizer(
        text,
        truncation=True,
        max_length=cfg.max_length,
        padding=False,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(
            input_ids=enc["input_ids"],
            attention_mask=enc.get("attention_mask"),
            output_attentions=True,
        )

    if outputs.attentions is None or len(outputs.attentions) == 0:
        raise RuntimeError("No attentions returned by model.")

    last_attn = outputs.attentions[-1][0]  # [heads, L, L]
    mean_heads = last_attn.mean(dim=0)  # [L, L]
    token_score = mean_heads.mean(dim=0)  # [L]

    input_ids = enc["input_ids"][0].detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    mask = enc["attention_mask"][0].detach().cpu().numpy().astype(bool)
    scores = token_score.detach().cpu().numpy()

    tokens = [tokens[i] for i in range(len(tokens)) if mask[i]]
    scores = scores[mask]
    return tokens, scores


def plot_attention(tokens: List[str], scores: np.ndarray, title: str, save_path: Path) -> List[int]:
    if len(tokens) == 0:
        return []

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
        ax.add_patch(plt.Rectangle((idx, 0), 1, 1, fill=False, edgecolor="cyan", linewidth=1.3))

    ax.set_xlabel("k-mer positions")
    ax.set_title(title)
    plt.xticks(rotation=90, fontsize=7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180)
    plt.close()

    return [int(x) for x in top_idx]


def generate_attention_visualizations(
    cfg: Config,
    device: torch.device,
    tokenizer,
    test_df: pd.DataFrame,
    best_model_state_path: Path,
    attention_dir: Path,
) -> List[Dict[str, object]]:
    vis_model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        trust_remote_code=True,
        output_attentions=True,
    )
    vis_model.load_state_dict(torch.load(best_model_state_path, map_location=device))
    vis_model.to(device)
    vis_model.eval()

    n_samples = min(cfg.attention_samples, len(test_df))
    sample_df = test_df.sample(n=n_samples, random_state=cfg.random_state).reset_index(drop=True)

    rows = []
    for i in range(n_samples):
        seq = sample_df.loc[i, "sequence"]
        try:
            tokens, scores = extract_attention_for_sequence(vis_model, tokenizer, seq, cfg, device)
            file_name = f"attention_sample_{i + 1}.png"
            save_path = attention_dir / file_name
            top_positions = plot_attention(tokens, scores, f"Attention Sample {i + 1}", save_path)

            rows.append(
                {
                    "sample_index": int(i),
                    "attention_plot": file_name,
                    "top_attention_positions": top_positions,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "sample_index": int(i),
                    "attention_error": str(exc),
                }
            )

    return rows


def main():
    cfg = Config()
    set_seed(cfg.random_state)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    attention_dir = output_dir / "attention_maps"
    attention_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "#" * 60)
    print("# DNABERT-2 Memory-Optimized DNA Classification")
    print("#" * 60)

    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        print("WARNING: No GPU detected. CPU mode will be slow.")

    df = pd.read_csv(cfg.dataset_path)
    if "noise_flag" not in df.columns:
        df["noise_flag"] = 0

    print(f"Loaded dataset: {len(df):,} rows")

    train_df, val_df, test_df = prepare_splits(df, cfg)
    print(f"Train/Val/Test: {len(train_df):,} / {len(val_df):,} / {len(test_df):,}")

    print(f"Loading tokenizer: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)

    collator = DNACollator(tokenizer=tokenizer, max_length=cfg.max_length)

    train_ds = DNAKmerDataset(train_df, cfg)
    val_ds = DNAKmerDataset(val_df, cfg)
    test_ds = DNAKmerDataset(test_df, cfg)

    pin_memory = cfg.pin_memory and device.type == "cuda"

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        collate_fn=collator,
    )

    print("Building model...")
    model = build_model(cfg, device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    start_time = time.time()

    print("\nTraining...")
    logs = train(model, train_loader, val_loader, cfg, device, output_dir)

    print("\nEvaluating best model on test set...")
    class_weights = torch.tensor(cfg.class_weights, dtype=torch.float, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    test_result = evaluate(model, test_loader, criterion, device)

    y_true = test_result["y_true"]
    y_pred = test_result["y_pred"]

    report = classification_report(
        y_true,
        y_pred,
        target_names=list(cfg.label_map),
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    print("\nClassification Report")
    print(classification_report(y_true, y_pred, target_names=list(cfg.label_map), digits=4, zero_division=0))

    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix")
    print(cm)

    chimp_to_jag = int(sum((np.array(y_true) == 1) & (np.array(y_pred) == 2)))
    print(f"Chimpanzee -> Jaguar errors: {chimp_to_jag}")

    noise_metrics = clean_noisy_accuracy(y_true, y_pred, test_result["noise_flags"])
    print(f"Clean accuracy: {noise_metrics['clean_accuracy']:.4f}")
    print(f"Noisy accuracy: {noise_metrics['noisy_accuracy']:.4f}")

    cm_path = output_dir / "confusion_matrix.png"
    plot_confusion(cm, list(cfg.label_map), cm_path)

    best_model_dir = output_dir / "best_model"
    best_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(best_model_dir)

    tokenizer_dir = output_dir / "tokenizer"
    tokenizer.save_pretrained(tokenizer_dir)

    best_model_state_path = output_dir / "best_model_state.pt"
    if best_model_state_path.exists():
        print("\nGenerating attention visualizations (post-training only)...")
        attention_summary = generate_attention_visualizations(
            cfg=cfg,
            device=device,
            tokenizer=tokenizer,
            test_df=test_df,
            best_model_state_path=best_model_state_path,
            attention_dir=attention_dir,
        )
    else:
        attention_summary = [{"error": "best_model_state.pt not found"}]

    eval_payload = {
        "test_loss": test_result["loss"],
        "test_accuracy": test_result["accuracy"],
        "test_macro_f1": test_result["macro_f1"],
        "clean_vs_noisy": noise_metrics,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "chimp_to_jag_errors": chimp_to_jag,
        "attention_summary": attention_summary,
    }

    logs_payload = {
        "config": asdict(cfg),
        "training_logs": logs,
        "runtime_minutes": (time.time() - start_time) / 60.0,
    }

    with open(output_dir / "evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    with open(output_dir / "training_logs.json", "w", encoding="utf-8") as f:
        json.dump(logs_payload, f, indent=2)

    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    print("\nSaved outputs")
    print(f"  Model: {best_model_dir}")
    print(f"  Tokenizer: {tokenizer_dir}")
    print(f"  Logs: {output_dir / 'training_logs.json'}")
    print(f"  Eval: {output_dir / 'evaluation_results.json'}")
    print(f"  Attention maps: {attention_dir}")


if __name__ == "__main__":
    main()
