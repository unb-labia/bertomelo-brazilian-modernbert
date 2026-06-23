"""
Central configuration module for the data pipeline.
Handles directory paths, hyperparameter defaults, and toggles for execution phases.
"""

import os
import logging

logger = logging.getLogger(__name__)

# Execution Flags
# Set to True to re-download and re-process the raw datasets. 
# Set to False to load pre-processed splits from disk.
LOAD_AND_PREPROCESS_DATASET = False

# Set to True to train a new tokenizer from scratch on the processed data.
# Set to False to load an existing tokenizer from disk.
TRAIN_TOKENIZER = False

# Directory Paths 
# Attempts to map to an HPC cluster's $WORK space. 
# Falls back to the current local working directory if $WORK is not set, 
# ensuring out-of-the-box compatibility for external researchers.
WORK_DIR = os.getenv("WORK", os.getcwd())
DATA_FOLDER = os.path.join(WORK_DIR, "data")
CACHED_DATA_FOLDER = os.path.join(WORK_DIR, "data", "tmpdata")

# Ensure required directories exist before pipeline execution
os.makedirs(DATA_FOLDER, exist_ok=True)
os.makedirs(CACHED_DATA_FOLDER, exist_ok=True)

# Tokenizer Configuration
# Toggle to bypass custom Unigram training and use an existing pretrained tokenizer
USE_ALTERNATIVE_TOKENIZER = False
ALTERNATIVE_TOKENIZER = "neuralmind/bert-large-portuguese-cased"

# Target vocabulary size for the custom Unigram tokenizer
VOCABULARY_SIZE = 32_768
# Maximum sequence length (context window) for the tokenized dataset
CONTEXT_SIZE = 1024

# Hugging Face Caching Configuration Note
# To prevent filling up home directories on cluster nodes, researchers should 
# route HF caches to the designated temporary data folder. 
# It is recommended to export these in the submission bash script (e.g., sbatch) 
# prior to running the Python module:
#
# export HF_HOME=/path/to/data/tmpdata
# export HF_DATASETS_CACHE=/path/to/data/tmpdata
# export TRANSFORMERS_CACHE=/path/to/data/tmpdata
# export HF_HUB_ENABLE_HF_TRANSFER=0

os.chdir(WORK_DIR)

logger.info("Working directory set: %s", os.getcwd())
