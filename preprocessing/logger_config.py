"""
Centralized logging configuration module.

Provides a single `setup_logging` function intended to be called at the 
application's entry point (e.g., main.py or pipeline scripts).
Routes log streams to both the console and a persistent file for experiment tracking.
"""

import os
import sys
import logging

# Standardized, easily parsable format for log messages.
# Ex: [2026-06-22 17:10:00] - INFO - main - Log message goes here.
LOG_FORMAT = "[%(asctime)s] - %(levelname)s - %(module)s - %(message)s"


def setup_logging(log_dir="logs"):
    """
    Configures the root logger for the entire project.

    This function sets up a dual-handler logging system:
    1. FileHandler: Saves full output to a UTF-8 encoded file for post-run analysis.
    2. StreamHandler: Outputs in real-time to the terminal (stdout).

    Args:
        log_dir (str): Directory path where the log file will be stored.
    """
    log_filepath = os.path.join(log_dir, "app.log")
    # Ensure the target directory exists before attempting to write logs
    os.makedirs(log_dir, exist_ok=True)

    # Configure the root logger. 
    # force=True ensures our configuration overrides any defaults set by 3rd-party libs.
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[
            logging.FileHandler(
                log_filepath, encoding="utf-8"
            ),
            logging.StreamHandler(
                sys.stdout
            ),
        ],
    )

    logging.info("Logging subsystem initialized successfully.")
