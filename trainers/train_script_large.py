"""
Pre-training script for ModernBERT Large (Masked Language Modeling).
Handles distributed training using Hugging Face Accelerate and Trainer API,
optimized with Flash Attention 2 and Torch Compile.
"""

import os
import torch

# Those environment variables must be set before hugging face imports
WORK_DIR = os.getenv("WORK", os.getcwd())
CACHED_DATA_FOLDER = os.path.join(WORK_DIR, "cached_data")
os.environ["HF_HOME"] = CACHED_DATA_FOLDER

os.environ["HF_DATASETS_CACHE"] = os.path.join(CACHED_DATA_FOLDER, "datasets")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHED_DATA_FOLDER, "models")
os.environ["TRITON_HIP_LLD_PATH"] = "/opt/rocm-6.4.1/lib/llvm/bin/ld.lld"

# Hugging Face imports
from datasets import load_dataset
from transformers import (
    ModernBertConfig,
    ModernBertForMaskedLM,
    DataCollatorForLanguageModeling,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from transformers.trainer_utils import get_last_checkpoint

from accelerate import Accelerator
from multiprocessing import cpu_count

def run_training():
    print('Starting')
    accelerator = Accelerator()

    # Workspace Configuration
    os.chdir(WORK_DIR)

    accelerator.print(f"Working directory: {os.getcwd()}")

    vocabulary_size = 32_768
    context_size = 1024
    tokenizer_name = f"tokenizers/custom/{vocabulary_size:_}"
    model_name = f"Modern/large-classiccc-erlstp-1024-unigram-32768-900ksteps"

    output_dir = f"training_test/{model_name}"
    os.makedirs(output_dir, exist_ok=True)

    # Load Dataset from Hub
    accelerator.print("Loading tokenized datasets...")
    ds = load_dataset(
        "unb-labia/CCCPT-unpadded-tokenized-ModBertBR-vs32Kmxlen1K",
        split=["train","validation"],
        num_proc=max(1, cpu_count()-1),        
    )

    train_ds = ds[0]
    test_ds = ds[1]

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, local_files_only=True, cache_dir=CACHED_DATA_FOLDER
    )

    # Initialize ModernBERT Large Configuration
    config = ModernBertConfig.from_pretrained(
        "answerdotai/ModernBERT-large",
        reference_compile=False,
        attn_implementation="flash_attention_2",
        vocab_size=vocabulary_size,
    )
    # Override defaults with custom pre-training specifications
    config.vocab_size = vocabulary_size
    config.max_position_embeddings = context_size
    config.global_rope_theta = 10000.0
    config.local_attention = 128

    # Standard BERT special tokens mapping
    config.pad_token_id = 0
    config.bos_token_id = 2
    config.cls_token_id = 2
    config.eos_token_id = 3
    config.sep_token_id = 3

    accelerator.print("Initializing Large model weights...")
    model = ModernBertForMaskedLM(config=config)
    # Reinitialize weights
    model.apply(model._init_weights)
    # NOTE: We do NOT call model.to("cuda") or model.half().
    # The Trainer, powered by Accelerate, will handle device placement and mixed precision.

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.3
    )

    early_stopping = EarlyStoppingCallback(early_stopping_patience=4)

    # Subsample validation set for faster evaluation cycles
    random_eval_dataset = test_ds.shuffle(seed=42).select(range(1_500_000))

    # Define training loop parameters
    # WARNING: per_device_train_batch_size=256 for a Large model requires massive VRAM.
    # External researchers should lower this and increase gradient_accumulation_steps to avoid OOM.
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=False,
        max_steps=2_000_000,
        per_device_train_batch_size=256,
        gradient_accumulation_steps=1,
        dataloader_num_workers=32,
        logging_strategy="steps",
        logging_first_step=True,
        logging_steps=1_000,
        save_strategy="steps",
        save_steps=10_000,
        save_total_limit=5,
        bf16=True,
        report_to=["tensorboard", "mlflow"],
        gradient_checkpointing=False,
        torch_compile=True, # Active for speed, but may require specific PyTorch versions for stability
        per_device_eval_batch_size=256,
        eval_strategy="steps",
        eval_steps=10_000, # Evaluates roughly every 5% of a 200k step run, or 0.5% of 2M
        load_best_model_at_end=True, 
        metric_for_best_model="eval_loss",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=random_eval_dataset,
        callbacks=[early_stopping],
        data_collator=data_collator,
    )

    accelerator.print("Starting training on all available GPUs...")
    last_checkpoint = None
    if os.path.isdir(output_dir):
        last_checkpoint = get_last_checkpoint(output_dir)

    if last_checkpoint is not None:
        accelerator.print(f"Resuming from checkpoint: {last_checkpoint}")
        trainer.train(resume_from_checkpoint=last_checkpoint)
    else:
        accelerator.print("No checkpoint found. Starting from scratch.")
        trainer.train()
    accelerator.print("Training complete!")

    # Save final model payload
    trainer.save_model("saved_models/Modern/BERTomelo-ModernBERT-Large-900steps-1k-erlstp")

if __name__ == "__main__":
    run_training()
