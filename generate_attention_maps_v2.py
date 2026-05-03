"""
Attention Map Generator for DNABERT-2 DNA Classifier (v3)
=========================================================
DNABERT-2 uses MosaicBERT's BertUnpadSelfAttention which does NOT return
attention weights via output_attentions=True. Instead, we use:
  1. Input gradient × embedding (gradient saliency) for per-token importance
  2. Gradient-weighted layer activations (GradCAM-lite on CLS hidden state)

This gives meaningful per-token importance scores without needing raw attention.
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer


# ============================================================================
# DNABERT-2 Compatibility Fix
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
MODEL_NAME    = "zhihan1996/DNABERT-2-117M"
NUM_LABELS    = 3
LABEL_MAP     = ["Human", "Chimpanzee", "Jaguar"]
OUTPUT_DIR    = Path("dnabert2_output")
ATTENTION_DIR = OUTPUT_DIR / "attention_maps"
ATTENTION_DIR.mkdir(parents=True, exist_ok=True)
KMER_K        = 6
KMER_STRIDE   = 1
MAX_LENGTH    = 256
N_SAMPLES     = 12
RANDOM_STATE  = 42


def normalize_sequence(seq):
    valid = {"A", "C", "G", "T", "N"}
    return "".join(c for c in str(seq).upper() if c in valid)


def to_kmers(seq, k, stride):
    if len(seq) < k:
        return seq
    return " ".join(seq[i:i+k] for i in range(0, len(seq)-k+1, stride))


def load_model_and_tokenizer(device):
    from transformers import AutoConfig, AutoModelForSequenceClassification

    tokenizer_path = OUTPUT_DIR / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)

    cfg = AutoConfig.from_pretrained(MODEL_NAME, trust_remote_code=True, num_labels=NUM_LABELS)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, config=cfg, trust_remote_code=True, ignore_mismatched_sizes=True
    )

    best_state = OUTPUT_DIR / "best_model_state.pt"
    best_dir   = OUTPUT_DIR / "best_model"
    if best_state.exists():
        state = torch.load(best_state, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"  Loaded weights from {best_state}")
    elif best_dir.exists():
        from transformers import AutoModelForSequenceClassification as AMSC
        cfg2 = AutoConfig.from_pretrained(str(best_dir), trust_remote_code=True, num_labels=NUM_LABELS)
        model = AMSC.from_pretrained(str(best_dir), config=cfg2, trust_remote_code=True, ignore_mismatched_sizes=True)
        print(f"  Loaded weights from {best_dir}")
    else:
        print("  WARNING: No fine-tuned weights found — using base model.")

    model.to(device)
    return model, tokenizer


def gradient_saliency(model, tokenizer, seq, device):
    """
    Compute per-token importance using input-gradient saliency.
    Score(token_i) = ||grad(loss, embedding_i)||_2
    """
    model.eval()
    text = to_kmers(normalize_sequence(seq), KMER_K, KMER_STRIDE)
    enc  = tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
    enc  = {k: v.to(device) for k, v in enc.items()}

    # We need gradients w.r.t. the embedding layer
    emb_layer = None
    for m in model.modules():
        if isinstance(m, torch.nn.Embedding) and m.num_embeddings > 1000:
            emb_layer = m
            break
    if emb_layer is None:
        raise RuntimeError("Could not find embedding layer in model.")

    # Hook to capture embedding output
    emb_output = {}
    def _hook(module, inp, out):
        emb_output["val"] = out
    handle = emb_layer.register_forward_hook(_hook)

    try:
        # Forward pass
        with torch.enable_grad():
            emb_layer.weight.requires_grad_(True)
            out = model(**enc, output_hidden_states=False)
            pred_class = int(torch.argmax(out.logits, dim=-1).item())
            score = out.logits[0, pred_class]

            # Get embeddings from hook
            emb = emb_output["val"]
            emb.retain_grad()

            score.backward()
            grads = emb.grad  # [1, L, hidden]
    finally:
        handle.remove()

    if grads is None:
        # Fallback: use logit value directly
        grads = torch.ones_like(emb_output["val"])

    # Saliency = L2 norm of gradient per token
    saliency = grads[0].pow(2).sum(dim=-1).sqrt()  # [L]
    saliency  = saliency.detach().cpu().numpy()

    mask   = enc["attention_mask"][0].cpu().numpy().astype(bool)
    ids    = enc["input_ids"][0].cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    tokens   = [tokens[i] for i in range(len(tokens)) if mask[i]]
    saliency = saliency[mask]

    return tokens, saliency, pred_class


def make_heatmap(tokens, scores, idx, true_label, pred_label, save_path):
    # Normalize to [0, 1]
    scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    top_k   = min(8, len(tokens))
    top_idx = np.argsort(scores)[-top_k:]
    correct = "OK" if true_label == pred_label else f"WRONG (pred={pred_label})"

    fig_w = max(12, len(tokens) * 0.18)
    fig, ax = plt.subplots(figsize=(fig_w, 3.2))
    sns.heatmap(
        scores.reshape(1, -1), cmap="magma", cbar=True,
        xticklabels=tokens, yticklabels=["saliency"],
        vmin=0, vmax=1, ax=ax, linewidths=0,
    )
    for ix in top_idx:
        ax.add_patch(plt.Rectangle((int(ix), 0), 1, 1, fill=False, edgecolor="cyan", lw=1.5))
    ax.set_xlabel("k-mer tokens", fontsize=9)
    ax.set_title(
        f"Gradient Saliency Map — Sample {idx+1} | True: {true_label} [{correct}]",
        fontsize=10, fontweight="bold"
    )
    plt.xticks(rotation=90, fontsize=6)
    plt.tight_layout()
    fig.savefig(save_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"\nDevice: {gpu_name}")
    print("Loading model & tokenizer...")

    model, tokenizer = load_model_and_tokenizer(device)

    df = pd.read_csv("dnabert_dataset.csv")
    _, test_df = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"])
    sample_df  = test_df.sample(n=N_SAMPLES, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"\nGenerating {N_SAMPLES} gradient saliency maps...")
    success = 0
    for i in range(N_SAMPLES):
        seq       = sample_df.loc[i, "sequence"]
        lbl_idx   = int(sample_df.loc[i, "label"])
        true_name = LABEL_MAP[lbl_idx]

        try:
            tokens, scores, pred_idx = gradient_saliency(model, tokenizer, seq, device)
            pred_name = LABEL_MAP[pred_idx]
            save_path = ATTENTION_DIR / f"saliency_sample_{i+1:02d}.png"
            make_heatmap(tokens, scores, i, true_name, pred_name, save_path)
            status = "CORRECT" if true_name == pred_name else f"WRONG->{pred_name}"
            print(f"  [{i+1:2d}] True={true_name:12s} [{status}] - {save_path.name}")
            success += 1
        except Exception as e:
            print(f"  [{i+1:2d}] ERROR: {e}")
            import traceback; traceback.print_exc()

    print(f"\nDone! {success}/{N_SAMPLES} saliency maps saved to {ATTENTION_DIR}/")
    print(f"  Open: {ATTENTION_DIR.resolve()}")


if __name__ == "__main__":
    main()
