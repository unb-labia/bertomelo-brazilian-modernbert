"""
Data preprocessing and heuristic filtering pipeline.
Applies quality filtering heuristics (word counts, stopword frequency, average word lengths)
to curate high-quality text matrices for Portuguese language modeling.
"""

import os
import logging
import nltk
from datasets import DatasetDict
from multiprocessing import cpu_count

from utils.text_helper import (
    get_document_metadata_paragraphs,
    get_document_metadata_entire_text,
)

nltk.download("stopwords")
stopwords = nltk.corpus.stopwords.words("portuguese")

logger = logging.getLogger(__name__)


def clean_for_first_phase(dataset):
    """
    Applies strict data-quality filtering heuristics optimized for the first training phase.
    
    Heuristics enforced:
    - Token span count between 20 and 1024 words.
    - Contains at least 2 common Portuguese stopwords (ensures text is prose, not code/garbage lists).
    - Average word length matches normal linguistic profiles (2 to 15 characters).
    """

    cleaned_dataset = dataset.filter(
        lambda example: example["num_words"] >= 20
        and example["num_words"] <= 1024
        and example["stopwords"] >= 2
        and example["average"] >= 2
        and example["average"] <= 15
    )

    # Retain only the text payload
    cleaned_dataset = cleaned_dataset.remove_columns(
        [col for col in cleaned_dataset.column_names if col != "text"]
    ) 
    return cleaned_dataset


def clean_for_second_phase(dataset):
    """
    Applies stricter length heuristics optimized for long-context windows or secondary training phases.
    
    Heuristics enforced:
    - Minimum token span count increased to 100 words.
    - Matches standard stopword density and character-per-word lengths.
    """
    cleaned_dataset = dataset.filter(
        lambda example: example["num_words"] >= 100
        and example["stopwords"] >= 2
        and example["average"] >= 2
        and example["average"] <= 15
    )

    # Retain only the text payload
    cleaned_dataset = cleaned_dataset.remove_columns(
        [col for col in cleaned_dataset.column_names if col != "text"]
    )
    return cleaned_dataset


def preprocess_concatenated_dataset(data_path, dataset):
    """
    Transforms raw corpora text into clean, structured paragraphs or sequence lengths.

    Args:
        data_path (str): Root directory where the preprocessed splits will be cached.
        dataset (DatasetDict): Original un-tokenized corpus containing 'train', 'test', and 'validation'.

    Returns:
        DatasetDict: Staged dataset ready for tokenizer execution.
    """
    logger.info("Preprocessing concatenated dataset")

    # Extract text slices mapping directly to structural paragraphs
    preprocessed_dataset = dataset['train'].map(
        get_document_metadata_paragraphs,
        batched=True,
        remove_columns=["text"],
        num_proc=max(1, cpu_count()-1),
    )

    # Alternative strategy: Chunk text sequence globally (commented out by default)
    # preprocessed_dataset = dataset.map(
    #     get_document_metadata_entire_text,
    #     batched=True,
    #     remove_columns=["text"],
    #     num_proc=cpu_count(),
    # )

    # Normalize paragraph feature names back to primary text identifiers
    preprocessed_dataset = preprocessed_dataset.rename_column(
        "paragraphs", "text"
    )

    logger.info("Cleaning for first training phase")
    cleaned_for_fist_phase = clean_for_first_phase(preprocessed_dataset)
    # cleaned_for_second_phase = clean_for_second_phase(preprocessed_dataset)

    # Re-package clean training matrix with static test and validation splits
    split_dataset = DatasetDict({
        'train': cleaned_for_fist_phase,
        'test': dataset['test'],
        'validation': dataset['validation'] # The 'train' split of the second split is the validation set
    })

    train_count = len(split_dataset["train"])
    logger.info(f"Total Training Samples available: {train_count:_}")

    # Persist the processed splits to local or network attached disk to bypass re-computation
    split_save_path = os.path.join(data_path, "split_datasets")
    split_dataset.save_to_disk(split_save_path)
    logger.info("Splitted dataset saved on %s", split_save_path)

    return split_dataset
