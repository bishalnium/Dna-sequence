"""
Google Colab Setup & Run Script for DNABERT-2 Pipeline
======================================================
Copy and paste these cells into a Google Colab notebook.
Make sure to select GPU runtime: Runtime -> Change runtime type -> T4 GPU
"""

# ============================================================================
# CELL 1: Install Dependencies
# ============================================================================
# !pip install -q transformers torch pandas scikit-learn triton einops

# ============================================================================
# CELL 2: Upload Dataset
# ============================================================================
# Option A: Upload from local machine
# from google.colab import files
# uploaded = files.upload()  # Upload dnabert_dataset.csv

# Option B: Mount Google Drive (if dataset is stored there)
# from google.colab import drive
# drive.mount('/content/drive')
# !cp /content/drive/MyDrive/DNA_SEQ/dnabert_dataset.csv .

# ============================================================================
# CELL 3: Verify GPU
# ============================================================================
# import torch
# print(f"PyTorch version: {torch.__version__}")
# print(f"CUDA available: {torch.cuda.is_available()}")
# if torch.cuda.is_available():
#     print(f"GPU: {torch.cuda.get_device_name(0)}")
#     print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")

# ============================================================================
# CELL 4: Upload and Run the Pipeline Script
# ============================================================================
# Option A: Upload the script
# from google.colab import files
# uploaded = files.upload()  # Upload dnabert2_training_pipeline.py
# !python dnabert2_training_pipeline.py

# Option B: Copy the entire pipeline code into a cell and run it directly
# (Paste the contents of dnabert2_training_pipeline.py into a code cell)

# ============================================================================
# CELL 5: Download Results (after training completes)
# ============================================================================
# import shutil
# shutil.make_archive("dnabert2_output", "zip", "dnabert2_output")
# from google.colab import files
# files.download("dnabert2_output.zip")
