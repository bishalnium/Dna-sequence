"""
Save Base (Zero-Shot) HuggingFace DNABERT-2 Model Locally
==========================================================
Downloads the base zhihan1996/DNABERT-2-117M model with a 3-class
classification head (random weights) and saves it alongside the
fine-tuned model so both are available for comparison.

Usage:
    python save_base_model.py
"""
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
from transformers import AutoTokenizer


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
# Main
# ============================================================================
MODEL_NAME = "zhihan1996/DNABERT-2-117M"
NUM_LABELS = 3
LABEL_MAP  = ["Human", "Chimpanzee", "Jaguar"]

OUTPUT_DIR       = Path("dnabert2_output")
BASE_MODEL_DIR   = OUTPUT_DIR / "base_model_zeroshot"


def main():
    print("=" * 60)
    print("  Saving Base HuggingFace DNABERT-2 Model (Zero-Shot)")
    print("=" * 60)

    from transformers import AutoConfig, AutoModelForSequenceClassification

    # 1. Download config
    print("\n[1/3] Loading config from HuggingFace...")
    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        num_labels=NUM_LABELS,
    )
    # Add label info to config
    config.id2label = {i: name for i, name in enumerate(LABEL_MAP)}
    config.label2id = {name: i for i, name in enumerate(LABEL_MAP)}

    # 2. Download model
    print("[2/3] Downloading base model weights from HuggingFace...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        config=config,
        trust_remote_code=True,
        ignore_mismatched_sizes=True,
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"       Model: {type(model).__name__}")
    print(f"       Parameters: {total_params:,}")

    # 3. Save locally
    print(f"[3/3] Saving to: {BASE_MODEL_DIR}/")
    BASE_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(BASE_MODEL_DIR)

    # Also save tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.save_pretrained(BASE_MODEL_DIR)

    print("\n" + "=" * 60)
    print("  DONE! Base model saved.")
    print("=" * 60)
    print(f"\n  Location: {BASE_MODEL_DIR.resolve()}")
    print(f"  Files:")
    for f in sorted(BASE_MODEL_DIR.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024) if f.is_file() else 0
        if f.is_file():
            print(f"    {f.name:40s} {size_mb:8.2f} MB")

    print(f"\n  NOTE: This model has a RANDOM classifier head.")
    print(f"  It has NOT been trained on your DNA dataset.")
    print(f"  Expected accuracy: ~30% (random for 3 classes)")
    print()

    # Summary of both models
    print("=" * 60)
    print("  BOTH MODELS IN PROJECT:")
    print("=" * 60)
    print(f"  1. Fine-tuned DNABERT-2  -> dnabert2_output/best_model/")
    print(f"     Accuracy: 78.36% | Macro F1: 78.63%")
    print()
    print(f"  2. Base DNABERT-2 (HF)   -> dnabert2_output/base_model_zeroshot/")
    print(f"     Accuracy: 30.67% | Macro F1: 30.46% (zero-shot)")
    print("=" * 60)


if __name__ == "__main__":
    main()
