"""
Main execution script for the data preparation pipeline.
Handles downloading, preprocessing, splitting, and tokenizing text datasets
prior to model training.
"""

import os
import logging
import shutil

import datasets
from transformers import AutoTokenizer
from datasets import load_from_disk

from configs import (
    CACHED_DATA_FOLDER,
    WORK_DIR,
    DATA_FOLDER,
    VOCABULARY_SIZE,
    CONTEXT_SIZE,
    LOAD_AND_PREPROCESS_DATASET,
    TRAIN_TOKENIZER,
    ALTERNATIVE_TOKENIZER,
    USE_ALTERNATIVE_TOKENIZER,
)

from logger_config import setup_logging
from health_check import health_check
from data_collect.load_datasets import (
    load_all_datasets,
)
from data_preprocessing.preprocess_datasets import (
    preprocess_concatenated_dataset,
)
from data_preprocessing.preprocess_tokenizer import (
    create_and_train_tokenizer,
    evaluate_fertility,
    tokenize_dataset_with_padding,
)

# Initialize logging configuration
setup_logging()
logger = logging.getLogger(__name__)


def main_preprocessing():
    """
    Executes the data processing pipeline.
    
    Workflow:
    1. Optionally loads and preprocesses raw datasets from HuggingFace.
    2. Clears temporary cache to manage disk space constraints.
    3. Initializes or trains a tokenizer (custom or alternative).
    4. Applies padding and tokenization to the dataset.
    """

    logger.info(f"HF Default Cache: {datasets.config.HF_DATASETS_CACHE}")
    logger.info(f"Custom Cache Target: {CACHED_DATA_FOLDER}")

    split_save_path = os.path.join(DATA_FOLDER, "split_datasets")

    if LOAD_AND_PREPROCESS_DATASET:
        logger.info(
            "LOAD_AND_PREPROCESS_DATASET is True. Running full preprocessing..."
        )

        # Pull datasets into the designated custom cache
        raw_datasets = load_all_datasets(cached_data_folder=CACHED_DATA_FOLDER)

        # Clear the Hugging Face hub cache to prevent out-of-storage errors on clusters
        hub_path = os.path.join(CACHED_DATA_FOLDER, "hub")
        if os.path.exists(hub_path):
            logger.warning(
                f"Deleting {hub_path} to free space for processing..."
            )
            shutil.rmtree(hub_path)

        splitted_dataset = preprocess_concatenated_dataset(
            DATA_FOLDER, raw_datasets
        )
    else:
        logger.info(
            f"LOAD_AND_PREPROCESS_DATASET is False. Loading from {split_save_path}..."
        )
        if not os.path.isdir(split_save_path):
            logger.error(
                f"Dataset not found at {split_save_path}. Set LOAD_AND_PREPROCESS_DATASET=True in configs to create it."
            )
            raise FileNotFoundError(f"Directory not found: {split_save_path}")

        logger.info(
            f"Loading pre-saved split dataset from {split_save_path}..."
        )
        splitted_dataset = load_from_disk(split_save_path)

    if USE_ALTERNATIVE_TOKENIZER:
        # Load a pre-trained fallback tokenizer (e.g., standard BERT)
        tokenizer = AutoTokenizer.from_pretrained(ALTERNATIVE_TOKENIZER)
    else:
        # Train a custom tokenizer from scratch on the target dataset
        tokenizer = create_and_train_tokenizer(
            VOCABULARY_SIZE, CONTEXT_SIZE, splitted_dataset, TRAIN_TOKENIZER
        )
        
        
    # Optional fertility evaluation step (commented out by default to save execution time)
    # evaluate_fertility(tokenizer, splitted_dataset)

    # Apply the tokenizer across the entire dataset with uniform padding
    tokenized_dataset = tokenize_dataset_with_padding(
        data_folder=DATA_FOLDER,
        tokenizer=tokenizer,
        vocabulary_size=VOCABULARY_SIZE,
        context_size=CONTEXT_SIZE,
        input_dataset=splitted_dataset,
    )
    logger.info(tokenized_dataset)


if __name__ == "__main__":
    health_check()
    main_preprocessing()
