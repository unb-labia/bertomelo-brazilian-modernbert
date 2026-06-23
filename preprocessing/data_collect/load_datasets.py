"""
Dataset collection and staging module for pre-training.
Handles downloading, column filtering, and splitting of various Brazilian Portuguese 
corpora (Wikipedia, brWaC, ClassiCC-PT, etc.) using Hugging Face Datasets.
"""

import logging
from multiprocessing import cpu_count
from datasets import load_dataset, concatenate_datasets, DatasetDict

from utils.text_helper import paragraph_to_document

logger = logging.getLogger(__name__)


def load_wikipedia_pages(cached_data_folder: str):
    """
    Loads the official Wikimedia Portuguese Wikipedia dump.
    """
    wikipedia = load_dataset(
        "wikimedia/wikipedia",
        "20231101.pt",
        split="train",
        num_proc=max(1, cpu_count()-1),
        #cache_dir=cached_data_folder,
    )

    return wikipedia


def load_brwac(cached_data_folder: str):
    """
    Loads and cleans the brWaC (Brazilian Web Corpus).
    Reconstructs documents from raw paragraph splits to maximize context length.
    """
    brwac = load_dataset(
        "dominguesm/brwac",
        split="train",
        num_proc=max(1, cpu_count()-1),
        cache_dir=cached_data_folder,
        trust_remote_code=True,
    )

    # Re-structure web crawling paragraphs back into full documents
    cleaned_brwac = brwac.map(
        paragraph_to_document,
        batched=True,
        remove_columns=["text"],
        num_proc=max(1, cpu_count()-1),
    )

    return cleaned_brwac

def load_ccpt(cached_data_folder: str):
    """
    Loads the alternative TucanoBR curated Portuguese Wikipedia dataset.
    """
    ccpt = load_dataset(
        "ClassiCC-Corpus/ClassiCC-PT",
        split="train",
        num_proc=max(1, cpu_count()-1),
        cache_dir=cached_data_folder
    )

    return ccpt

def load_CCCPT_spacy(cached_data_folder: str):
    """
    Loads the pre-tokenized, unpadded CCCPT dataset filtered with spaCy.
    """
    cccspacy = load_dataset(
        "unb-labia/CCCPT-unpadded-tokenized-ModBertBR-vs32Kmxlen1Kspacy",
        #split="train",
        num_proc=max(1, cpu_count()-1),
        cache_dir=cached_data_folder
    )

    return cccspacy

def load_all_datasets(cached_data_folder: str):
    """
    Aggregates, splits, and formats the target corpora into downstream train, 
    test, and validation splits.

    Args:
        cached_data_folder (str): Directory paths where downloaded data is cached.

    Returns:
        DatasetDict: Dictionary containing 'train', 'test', and 'validation' splits.
    """

    logger.info("Loading all datasets")

    # Load primary experimental corpus
    ccpt = load_ccpt(cached_data_folder)
    ccpt = ccpt.select_columns(["text"])

    # Stratify into strict, reproducible splits (80/10/10) across fixed seeds
    ccpt_train_testvalid = ccpt.train_test_split(test_size=0.2, shuffle=True, seed=42)
    ccpttest_valid = ccpt_train_testvalid['test'].train_test_split(test_size=0.5, shuffle=True, seed=42)

    train_test_valid_dataset = DatasetDict({
        'train': ccpt_train_testvalid['train'],
        'test': ccpttest_valid['test'],
        'validation': ccpttest_valid['train'] # The 'train' split of the second split is the validation set
    })

    # wikipedia = load_wikipedia_pages(cached_data_folder)
    # brwac = load_brwac(cached_data_folder)

    # wikipedia = wikipedia.select_columns(["text"])
    # brwac = brwac.select_columns(["text"])

    # raw_datasets = concatenate_datasets([wikipedia, brwac])

    raw_datasets = train_test_valid_dataset
    
    logger.info("Finished loading all datasets")
    return raw_datasets