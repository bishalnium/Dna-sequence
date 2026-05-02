import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import dnabert2_training_pipeline as p


def main():
    cfg = p.Config()
    out = Path(cfg.output_dir)
    att_dir = out / "attention_maps"
    att_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    best_state = out / "best_model_state.pt"
    model.load_state_dict(torch.load(best_state, map_location=device), strict=False)

    df = pd.read_csv(cfg.dataset_path)
    if "noise_flag" not in df.columns:
        df["noise_flag"] = 0

    _, _, test_df = p.prepare_splits(df, cfg)
    sample_df = test_df.sample(n=min(cfg.attention_samples, len(test_df)), random_state=cfg.random_state).reset_index(drop=True)

    summary = []

    for i, row in sample_df.iterrows():
        seq = p.normalize_sequence(row["sequence"])
        text = p.sequence_to_kmers(seq, cfg.kmer_k, cfg.kmer_stride)

        enc = tokenizer(
            text,
            truncation=True,
            max_length=cfg.max_length,
            padding=False,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc, output_hidden_states=True, return_dict=True)

        if outputs.hidden_states is None:
            summary.append({"sample_index": int(i), "error": "No hidden states returned"})
            continue

        hidden = outputs.hidden_states
        if isinstance(hidden, (tuple, list)):
            last_hidden = hidden[-1]
        else:
            last_hidden = hidden

        if last_hidden.dim() == 3:
            last_hidden = last_hidden[0]
        elif last_hidden.dim() != 2:
            summary.append({"sample_index": int(i), "error": f"Unexpected hidden shape: {tuple(last_hidden.shape)}"})
            continue

        scores = torch.norm(last_hidden, dim=-1).detach().cpu().numpy()  # [L]

        input_ids = enc["input_ids"][0].detach().cpu().tolist()
        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        mask = enc["attention_mask"][0].detach().cpu().numpy().astype(bool)

        tokens = [tokens[j] for j in range(len(tokens)) if mask[j]]
        scores = scores[mask]

        if len(tokens) == 0:
            summary.append({"sample_index": int(i), "error": "Empty tokens after masking"})
            continue

        top_k = min(8, len(tokens))
        top_idx = np.argsort(scores)[-top_k:]

        plt.figure(figsize=(max(10, len(tokens) * 0.16), 2.8))
        ax = sns.heatmap(
            scores.reshape(1, -1),
            cmap="magma",
            cbar=True,
            xticklabels=tokens,
            yticklabels=["importance"],
        )
        for idx in top_idx:
            ax.add_patch(plt.Rectangle((int(idx), 0), 1, 1, fill=False, edgecolor="cyan", linewidth=1.3))

        ax.set_xlabel("k-mer positions")
        ax.set_title(f"Attention-like map Sample {i + 1}")
        plt.xticks(rotation=90, fontsize=7)
        plt.tight_layout()

        file_name = f"attention_sample_{i + 1}.png"
        plt.savefig(att_dir / file_name, dpi=180)
        plt.close()

        summary.append(
            {
                "sample_index": int(i),
                "attention_plot": file_name,
                "top_positions": [int(x) for x in top_idx],
            }
        )

    with open(att_dir / "attention_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    created = sum(1 for row in summary if "attention_plot" in row)
    print(f"Generated maps: {created}")


if __name__ == "__main__":
    main()
