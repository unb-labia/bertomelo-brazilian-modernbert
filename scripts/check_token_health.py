"""
Training Diagnostic and Debugging Utilities.
Used to investigate Segmentation Faults and OOM errors during distributed training.
Analyzes batch density and checks for out-of-bounds token IDs that crash embedding layers,
particularly when debugging hardware-specific issues (e.g., AMD ROCm + Flash Attention).
"""

import os
import sys
from datasets import load_from_disk
from tqdm import tqdm
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from preprocessing.configs import DATA_FOLDER, VOCAB_SIZE, CONTEXT_SIZE

PAD_TOKEN_ID = 0

def check_batch_density(
        crash_step: int = 4850,
        lookback: int = 5,
        per_device_batch_size: int = 32,
        num_gpus: int = 8
    ):
    """
    Analyzes the token density (padding vs. real tokens) of batches leading up to a crash.
    Highly variable density can sometimes trigger hardware-level memory allocation faults.
    """
    global_batch_size = per_device_batch_size * num_gpus

    dataset_path = os.path.join(
        DATA_FOLDER,
        f"padded-tokenized-for-training/custom/vocab_size:{VOCAB_SIZE:_}/context_size:{CONTEXT_SIZE}",
    )

    print(f"Loading dataset from: {dataset_path}")
    try:
        dataset = load_from_disk(dataset_path)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Calculate indices based on the crash step
    start_step = max(0, crash_step - lookback)
    end_step = crash_step + 150

    print(f"\n--- Analyzing Batches from Step {start_step} to {crash_step} ---")
    print(f"Global Batch Size: {global_batch_size} ({num_gpus} GPUs @ {per_device_batch_size}/device)")
    print(f"Pad Token ID: {PAD_TOKEN_ID}")
    print("-" * 75)
    print(f"{'Step':<10} | {'Avg Real Tokens':<20} | {'Max Real Tokens':<20} | {'% Full (Density)':<15}")
    print("-" * 75)

    for step in range(start_step, end_step):
        start_idx = step * global_batch_size
        end_idx = start_idx + global_batch_size

        # Guard for end of dataset
        if start_idx >= len(dataset):
            print(f"Step {step}: Index out of bounds")
            break

        batch_samples = dataset.select(range(start_idx, min(end_idx, len(dataset))))

        # Calculate padding density
        real_token_counts = []
        for sample in batch_samples:
            input_ids = np.array(sample["input_ids"])
            real_tokens = np.sum(input_ids != PAD_TOKEN_ID)
            real_token_counts.append(real_tokens)

        avg_real = np.mean(real_token_counts)
        max_real = np.max(real_token_counts)
        density = (avg_real / CONTEXT_SIZE) * 100

        marker = " <--- CRASH STEP" if step == crash_step else ""
        print(f"{step:<10} | {avg_real:<20.1f} | {max_real:<20} | {density:<14.1f}%{marker}")


def debug_data(
        crash_step: int = 4850,
        window: int = 10,
        per_device_batch_size: int = 32,
        num_gpus: int = 8,
    ):
    """
    Scans the dataset surrounding a crash step for boundary violations.
    Token IDs exceeding the vocabulary size or dropping below 0 will cause 
    C-level segmentation faults in PyTorch embedding layers.
    """
    dataset_path = os.path.join(
        DATA_FOLDER,
        f"unpadded-tokenized-for-training/custom/vocab_size:{VOCAB_SIZE:_}/context_size:{CONTEXT_SIZE}",
    )

    print(f"Loading dataset from: {dataset_path}")
    try:
        dataset = load_from_disk(dataset_path)
    except FileNotFoundError:
        print("Dataset not found. Check the path and configs.")
        return

    global_batch_size = per_device_batch_size * num_gpus

    # Define the index scan window
    start_idx = max(0, (crash_step - window) * global_batch_size)
    end_idx = min(len(dataset), (crash_step + window) * global_batch_size)

    print("\n--- Debugging Crash Zone ---")
    print(f"Crash Step: {crash_step}")
    print(f"Scanning Dataset Indices: {start_idx} to {end_idx}")
    print(f"Total samples to scan: {end_idx - start_idx}")
    print("-" * 30)

    found_issues = False
    subset = dataset.select(range(start_idx, end_idx))

    for i, sample in tqdm(enumerate(subset), total=len(subset), desc="Scanning Tokens"):
        original_idx = start_idx + i
        input_ids = sample["input_ids"]

        max_token = max(input_ids)
        min_token = min(input_ids)

        # 1. Check for Max Token ID (Primary cause of embedding Segfaults)
        if max_token >= VOCAB_SIZE:
            print(f"\n[CRITICAL FAIL] Index {original_idx}: Found Token ID {max_token} >= Vocab Size {VOCAB_SIZE}")
            found_issues = True

        # 2. Check for Negative Token IDs
        if min_token < 0:
            print(f"\n[CRITICAL FAIL] Index {original_idx}: Found Negative Token ID {min_token}")
            found_issues = True

        # 3. Check sequence length enforcement
        if len(input_ids) != CONTEXT_SIZE:
            print(f"\n[WARN] Index {original_idx}: Sequence length is {len(input_ids)}, expected {CONTEXT_SIZE}")

    if not found_issues:
        print("\n[SUCCESS] No data corruption found in the target crash zone.")
        print("Diagnosis: The pre-processed data is clean. The crash is likely hardware or framework related.")
        print("Action: If running on AMD ROCm, suspect a Flash Attention 2 bug. Switch to 'sdpa' in your training config.")
    else:
        print("\n[FAILURE] Data corruption detected. You must re-train your tokenizer or rebuild the dataset.")


if __name__ == "__main__":
    check_batch_density()
    debug_data(crash_step=4850)
