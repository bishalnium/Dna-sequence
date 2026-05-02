"""
DNA Sequence Preprocessing Pipeline for DNABERT
================================================
Converts raw FASTA files (Human, Chimpanzee, Jaguar) into a balanced,
biologically-realistic dataset suitable for DNABERT training.

Pipeline Steps:
    1. Load FASTA files using Biopython
    2. Minimal cleaning (uppercase, remove invalid chars, preserve N)
    3. Segment into fixed-length chunks
    4. Inject controlled sequencing noise
    5. Balance classes and assemble dataset
    6. Save as CSV with metadata

Author: DNA-SEQ Pipeline
Date: 2026-04-11
"""

import os
import re
import json
import random
import logging
import argparse
from typing import List, Tuple, Dict, Optional
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO

# ============================================================================
# Configuration
# ============================================================================

# Default paths (update to match your directory structure)
DEFAULT_FASTA_CONFIG = {
    "Human": {
        "path": r"F:\DNA_SEQ\Dataset\Homo_sapiens\ncbi_dataset\data\GCF_000001405.40\human.fna\human.fna",
        "label": 0,
    },
    "Chimpanzee": {
        "path": r"F:\DNA_SEQ\Dataset\Chimpanzee\ncbi_dataset\data\GCF_028858775.2\GCF_028858775.2_NHGRI_mPanTro3-v2.0_pri_genomic.fna",
        "label": 1,
    },
    "Jaguar": {
        "path": r"F:\DNA_SEQ\Dataset\Jaguar\ncbi_dataset\data\GCF_046562875.1\GCF_046562875.1_mPanOnc1_haplotype_2_genomic.fna",
        "label": 2,
    },
}

# Valid IUPAC nucleotide characters (including ambiguity codes)
VALID_NUCLEOTIDES = set("ACGTUNRYSWKMBDHV")
# Standard bases for substitution noise
STANDARD_BASES = ["A", "C", "G", "T"]

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================================
# 1. FASTA Loading
# ============================================================================

def load_fasta_sequences(
    fasta_path: str,
    max_sequences: Optional[int] = None,
    max_bases_per_record: Optional[int] = None,
) -> List[str]:
    """
    Load DNA sequences from a FASTA file using Biopython.

    Parameters
    ----------
    fasta_path : str
        Path to the FASTA file.
    max_sequences : int, optional
        Maximum number of records to load (None = all).
    max_bases_per_record : int, optional
        If set, truncate each record to this many bases. Useful for
        whole-genome FASTA files where individual chromosomes are
        hundreds of millions of bases long.

    Returns
    -------
    list of str
        Raw DNA sequence strings (headers discarded).
    """
    logger.info(f"Loading FASTA: {fasta_path}")
    if not os.path.isfile(fasta_path):
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    sequences = []
    count = 0
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq_str = str(record.seq)
        if max_bases_per_record and len(seq_str) > max_bases_per_record:
            seq_str = seq_str[:max_bases_per_record]
        sequences.append(seq_str)
        count += 1
        if count % 10_000 == 0:
            logger.info(f"  ... loaded {count:,} records so far")
        if max_sequences and count >= max_sequences:
            break

    total_bases = sum(len(s) for s in sequences)
    logger.info(
        f"  Loaded {len(sequences):,} sequences "
        f"({total_bases:,} bases) from {Path(fasta_path).name}"
    )
    return sequences


# ============================================================================
# 2. Sequence Cleaning (Minimal)
# ============================================================================

def clean_sequence(
    sequence: str,
    valid_chars: set = VALID_NUCLEOTIDES,
) -> str:
    """
    Minimally clean a DNA sequence.

    - Convert to uppercase.
    - Remove only completely invalid characters (non-IUPAC).
    - Preserve ambiguous nucleotides (N, R, Y, etc.) and all
      biologically meaningful repetitive patterns.

    Parameters
    ----------
    sequence : str
        Raw DNA sequence string.
    valid_chars : set
        Set of valid IUPAC nucleotide characters.

    Returns
    -------
    str
        Cleaned DNA sequence (uppercase, invalid chars removed).
    """
    # Step 1: Uppercase
    seq_upper = sequence.upper()

    # Step 2: Remove only characters outside the IUPAC alphabet
    # This preserves N, ambiguous bases, and ALL repetitive patterns
    pattern = f"[^{''.join(valid_chars)}]"
    cleaned = re.sub(pattern, "", seq_upper)

    return cleaned


def clean_sequences(sequences: List[str]) -> List[str]:
    """Apply minimal cleaning to a list of sequences."""
    cleaned = []
    for seq in sequences:
        c = clean_sequence(seq)
        if len(c) > 0:
            cleaned.append(c)
    return cleaned


# ============================================================================
# 3. Sequence Segmentation
# ============================================================================

def chunk_sequence(
    sequence: str,
    chunk_size: int = 150,
    step_size: Optional[int] = None,
) -> List[str]:
    """
    Split a long sequence into fixed-length, non-overlapping (or overlapping)
    chunks. Discards the trailing fragment if shorter than chunk_size.

    Parameters
    ----------
    sequence : str
        The cleaned DNA sequence.
    chunk_size : int
        Length of each chunk (default 150 nt).
    step_size : int, optional
        Stride between chunk starts. Defaults to chunk_size (no overlap).

    Returns
    -------
    list of str
        Equal-length DNA chunks.
    """
    if step_size is None:
        step_size = chunk_size

    chunks = []
    for i in range(0, len(sequence) - chunk_size + 1, step_size):
        chunks.append(sequence[i : i + chunk_size])
    return chunks


def chunk_all_sequences(
    sequences: List[str],
    chunk_size: int = 150,
    step_size: Optional[int] = None,
) -> List[str]:
    """Chunk every sequence in a list and flatten results."""
    all_chunks = []
    for seq in sequences:
        all_chunks.extend(chunk_sequence(seq, chunk_size, step_size))
    logger.info(
        f"  Chunked into {len(all_chunks):,} segments "
        f"(chunk_size={chunk_size}, step={step_size or chunk_size})"
    )
    return all_chunks


# ============================================================================
# 4. Real-World Noise Simulation
# ============================================================================

def inject_substitution_noise(
    sequence: str,
    substitution_rate: float = 0.02,
    rng: np.random.Generator = None,
) -> Tuple[str, bool]:
    """
    Introduce random nucleotide substitution errors.

    Parameters
    ----------
    sequence : str
        Clean DNA sequence.
    substitution_rate : float
        Probability of each base being substituted (1–5% realistic).
    rng : numpy Generator
        Random number generator for reproducibility.

    Returns
    -------
    tuple (str, bool)
        (Possibly-noisy sequence, flag indicating if noise was applied).
    """
    if rng is None:
        rng = np.random.default_rng()

    seq_list = list(sequence)
    noisy = False

    for i in range(len(seq_list)):
        if rng.random() < substitution_rate:
            original = seq_list[i]
            # Substitute with a different base
            alternatives = [b for b in STANDARD_BASES if b != original]
            if alternatives:
                seq_list[i] = rng.choice(alternatives)
                noisy = True

    return "".join(seq_list), noisy


def inject_indel_noise(
    sequence: str,
    indel_rate: float = 0.002,
    rng: np.random.Generator = None,
) -> Tuple[str, bool]:
    """
    Introduce insertion/deletion errors at a very low rate.

    Parameters
    ----------
    sequence : str
        DNA sequence.
    indel_rate : float
        Probability per position of an indel event.
    rng : numpy Generator
        Random number generator.

    Returns
    -------
    tuple (str, bool)
        (Modified sequence, True if any indels were applied).
    """
    if rng is None:
        rng = np.random.default_rng()

    result = []
    modified = False

    for base in sequence:
        if rng.random() < indel_rate:
            modified = True
            if rng.random() < 0.5:
                # Insertion: add a random base before current base
                result.append(rng.choice(STANDARD_BASES))
                result.append(base)
            else:
                # Deletion: skip this base
                pass
        else:
            result.append(base)

    return "".join(result), modified


def apply_noise(
    sequence: str,
    noise_fraction: float = 0.30,
    substitution_rate: float = 0.02,
    indel_rate: float = 0.002,
    rng: np.random.Generator = None,
) -> Tuple[str, bool]:
    """
    Optionally apply noise to a DNA sequence.

    Only a fraction (`noise_fraction`) of sequences receive noise.
    This preserves a realistic mix of clean and noisy reads.

    Repetitive DNA patterns (homopolymers, tandem repeats like ATATAT,
    CGCGCG) are naturally preserved — we do NOT filter them out.

    Parameters
    ----------
    sequence : str
        Input DNA chunk.
    noise_fraction : float
        Fraction of sequences that should receive noise.
    substitution_rate : float
        Per-base substitution probability (for noisy sequences).
    indel_rate : float
        Per-base indel probability (for noisy sequences).
    rng : numpy Generator

    Returns
    -------
    tuple (str, bool)
        (Final sequence, noise_flag: True if noise was injected).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Decide whether this sequence gets noise
    if rng.random() >= noise_fraction:
        return sequence, False  # Clean sequence

    # Apply substitution noise
    seq, sub_applied = inject_substitution_noise(sequence, substitution_rate, rng)

    # Apply indel noise (very rare)
    seq, indel_applied = inject_indel_noise(seq, indel_rate, rng)

    return seq, sub_applied or indel_applied


# ============================================================================
# 5. Dataset Assembly & Balancing
# ============================================================================

def balance_classes(
    data: Dict[str, List[Tuple[str, bool]]],
    labels: Dict[str, int],
    max_per_class: Optional[int] = None,
    rng: np.random.Generator = None,
) -> pd.DataFrame:
    """
    Combine and balance sequences across species.

    Parameters
    ----------
    data : dict
        {species_name: [(sequence, noise_flag), ...]}.
    labels : dict
        {species_name: int_label}.
    max_per_class : int, optional
        Cap per class. If None, uses the size of the smallest class.
    rng : numpy Generator

    Returns
    -------
    pd.DataFrame
        Balanced dataset with columns: sequence, label, species, noise_flag.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Determine balance point
    class_sizes = {sp: len(seqs) for sp, seqs in data.items()}
    logger.info(f"Class sizes before balancing: {class_sizes}")

    min_size = min(class_sizes.values())
    if max_per_class is not None:
        target = min(min_size, max_per_class)
    else:
        target = min_size

    logger.info(f"Balancing to {target:,} sequences per class")

    rows = []
    for species, seq_list in data.items():
        # Random sample to balance
        indices = rng.choice(len(seq_list), size=target, replace=False)
        for idx in indices:
            seq, noise_flag = seq_list[idx]
            rows.append({
                "sequence": seq,
                "label": labels[species],
                "species": species,
                "noise_flag": int(noise_flag),
            })

    df = pd.DataFrame(rows)
    # Shuffle the entire dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    logger.info(f"Final dataset shape: {df.shape}")
    return df


# ============================================================================
# 6. Output
# ============================================================================

def save_dataset(
    df: pd.DataFrame,
    output_path: str,
    chunk_size: int,
    noise_fraction: float,
    substitution_rate: float,
) -> None:
    """
    Save the dataset as CSV and a companion metadata JSON file.

    Parameters
    ----------
    df : pd.DataFrame
        The final dataset.
    output_path : str
        Path for the CSV file.
    chunk_size : int
        Sequence length used.
    noise_fraction : float
        Fraction of sequences that were candidates for noise.
    substitution_rate : float
        Per-base substitution rate used.
    """
    # Save CSV
    df.to_csv(output_path, index=False)
    logger.info(f"Dataset saved to: {output_path}")

    # Metadata
    meta = {
        "total_sequences": len(df),
        "sequence_length": chunk_size,
        "sequences_per_class": df.groupby("species").size().to_dict(),
        "label_mapping": df.groupby("species")["label"].first().to_dict(),
        "noise_percentage": round(df["noise_flag"].mean() * 100, 2),
        "noise_fraction_setting": noise_fraction,
        "substitution_rate_setting": substitution_rate,
        "columns": list(df.columns),
    }

    meta_path = output_path.replace(".csv", "_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Metadata saved to: {meta_path}")

    # Print summary
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total sequences   : {meta['total_sequences']:,}")
    print(f"  Sequence length   : {meta['sequence_length']}")
    print(f"  Noise percentage  : {meta['noise_percentage']}%")
    print(f"  Label distribution:")
    for sp, count in meta["sequences_per_class"].items():
        print(f"    {sp:15s} => label {meta['label_mapping'][sp]} : {count:,}")
    print("=" * 60)


# ============================================================================
# 7. Main Pipeline
# ============================================================================

def run_pipeline(
    fasta_config: Dict = None,
    chunk_size: int = 150,
    step_size: Optional[int] = None,
    noise_fraction: float = 0.30,
    substitution_rate: float = 0.02,
    indel_rate: float = 0.002,
    max_per_class: Optional[int] = None,
    max_records_per_file: Optional[int] = None,
    max_bases_per_record: Optional[int] = None,
    max_chunks: Optional[int] = None,
    output_path: str = r"F:\DNA_SEQ\dnabert_dataset.csv",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Execute the full preprocessing pipeline.

    Parameters
    ----------
    fasta_config : dict
        Species configuration (paths, labels).
    chunk_size : int
        Fixed length for each DNA chunk (default: 150).
    step_size : int, optional
        Stride for chunking (default: same as chunk_size → no overlap).
    noise_fraction : float
        Fraction of chunks selected for noise injection (default: 0.30).
    substitution_rate : float
        Per-base substitution rate for noisy reads (default: 0.02 = 2%).
    indel_rate : float
        Per-base indel rate (default: 0.002 = 0.2%).
    max_per_class : int, optional
        Maximum sequences per species (for testing / memory limits).
    max_records_per_file : int, optional
        Limit FASTA records loaded per file (useful for testing).
    max_bases_per_record : int, optional
        Truncate each FASTA record to this many bases (useful for genomes).
    max_chunks : int, optional
        Maximum chunks to retain per species before noise injection.
        Essential when processing whole-genome files that produce millions
        of chunks. Chunks are randomly subsampled to this limit.
    output_path : str
        Output CSV file path.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        The final balanced dataset.
    """
    if fasta_config is None:
        fasta_config = DEFAULT_FASTA_CONFIG

    rng = np.random.default_rng(seed)

    all_data = {}   # {species: [(seq, noise_flag), ...]}
    labels = {}     # {species: int}

    for species, config in fasta_config.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing: {species} (label={config['label']})")
        logger.info(f"{'='*50}")

        labels[species] = config["label"]

        # --- Step 1: Load ---
        raw_seqs = load_fasta_sequences(
            config["path"],
            max_sequences=max_records_per_file,
            max_bases_per_record=max_bases_per_record,
        )

        # --- Step 2: Clean ---
        logger.info("Cleaning sequences (minimal: uppercase + remove invalid chars)...")
        cleaned = clean_sequences(raw_seqs)
        total_bases = sum(len(s) for s in cleaned)
        logger.info(f"  {len(cleaned):,} sequences, {total_bases:,} total bases after cleaning")

        # Free memory from raw sequences
        del raw_seqs

        # --- Step 3: Chunk ---
        logger.info(f"Chunking into {chunk_size}-nt segments...")
        chunks = chunk_all_sequences(cleaned, chunk_size, step_size)

        # Free memory from cleaned sequences
        del cleaned

        # Subsample chunks if limit specified (essential for whole-genome files)
        if max_chunks and len(chunks) > max_chunks:
            logger.info(f"  Subsampling {len(chunks):,} -> {max_chunks:,} chunks")
            indices = rng.choice(len(chunks), size=max_chunks, replace=False)
            chunks = [chunks[i] for i in sorted(indices)]

        # --- Step 4: Noise injection ---
        logger.info(
            f"Injecting noise (fraction={noise_fraction}, "
            f"sub_rate={substitution_rate}, indel_rate={indel_rate})..."
        )
        noisy_chunks = []
        for chunk in chunks:
            seq, flag = apply_noise(
                chunk,
                noise_fraction=noise_fraction,
                substitution_rate=substitution_rate,
                indel_rate=indel_rate,
                rng=rng,
            )
            noisy_chunks.append((seq, flag))

        noisy_count = sum(1 for _, f in noisy_chunks if f)
        logger.info(
            f"  {noisy_count:,}/{len(noisy_chunks):,} chunks received noise "
            f"({100*noisy_count/max(len(noisy_chunks),1):.1f}%)"
        )

        all_data[species] = noisy_chunks

    # --- Step 5: Balance & combine ---
    logger.info("\nBalancing classes...")
    df = balance_classes(all_data, labels, max_per_class=max_per_class, rng=rng)

    # --- DNABERT compatibility ---
    # Sequences are kept as raw DNA strings (A, C, G, T, N).
    # No integer encoding or manual k-mer generation.
    # Ready for DNABERT tokenizer input.

    # Post-noise, some sequences may have changed length due to indels.
    # Trim or pad to ensure uniform chunk_size.
    df["sequence"] = df["sequence"].apply(
        lambda s: s[:chunk_size].ljust(chunk_size, "N")
    )

    # --- Step 6: Save ---
    save_dataset(df, output_path, chunk_size, noise_fraction, substitution_rate)

    return df


# ============================================================================
# CLI Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="DNA Preprocessing Pipeline for DNABERT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test with limited data (recommended first run):
  python dna_preprocessing_pipeline.py --max-chunks 20000 --max-per-class 15000

  # Fast test with truncated genome records:
  python dna_preprocessing_pipeline.py --max-bases 5000000 --max-chunks 10000

  # Full run with custom chunk size:
  python dna_preprocessing_pipeline.py --chunk-size 200 --noise-fraction 0.25

  # Specify output path:
  python dna_preprocessing_pipeline.py -o my_dataset.csv
""",
    )
    parser.add_argument(
        "--chunk-size", type=int, default=150,
        help="Fixed sequence length (default: 150)",
    )
    parser.add_argument(
        "--step-size", type=int, default=None,
        help="Chunking stride (default: same as chunk-size)",
    )
    parser.add_argument(
        "--noise-fraction", type=float, default=0.30,
        help="Fraction of sequences receiving noise (default: 0.30)",
    )
    parser.add_argument(
        "--sub-rate", type=float, default=0.02,
        help="Per-base substitution rate (default: 0.02)",
    )
    parser.add_argument(
        "--indel-rate", type=float, default=0.002,
        help="Per-base indel rate (default: 0.002)",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=None,
        help="Max sequences per class (for memory/testing limits)",
    )
    parser.add_argument(
        "--max-records", type=int, default=None,
        help="Max FASTA records to load per species file",
    )
    parser.add_argument(
        "--max-bases", type=int, default=None,
        help="Max bases per FASTA record (truncates long chromosomes)",
    )
    parser.add_argument(
        "--max-chunks", type=int, default=None,
        help="Max chunks per species before noise injection",
    )
    parser.add_argument(
        "-o", "--output", type=str, default=r"F:\DNA_SEQ\dnabert_dataset.csv",
        help="Output CSV path",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )

    args = parser.parse_args()

    run_pipeline(
        chunk_size=args.chunk_size,
        step_size=args.step_size,
        noise_fraction=args.noise_fraction,
        substitution_rate=args.sub_rate,
        indel_rate=args.indel_rate,
        max_per_class=args.max_per_class,
        max_records_per_file=args.max_records,
        max_bases_per_record=args.max_bases,
        max_chunks=args.max_chunks,
        output_path=args.output,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
