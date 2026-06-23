"""
System environment validation and diagnostic tool.
Runs prior to distributed training to log node hostnames, GPU driver status,
and PyTorch hardware bindings for reproducibility and debugging.
"""

import subprocess
import logging
import torch

logger = logging.getLogger(__name__)


def health_check():
    """
    Executes system commands to record hardware availability and verifies 
    PyTorch's ability to interface with the available accelerators.
    """

    commands = [
        ["hostname"],
        ["rocm-smi"],
        # ["pip", "list"],
    ]

    for command in commands:
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, check=True
            )

            logger.info(result.stdout)
            if result.stderr:
                logger.info(result.stderr)

        except FileNotFoundError:
            logger.error(f"Error: Command '{command[0]}' not found.")
        except subprocess.CalledProcessError as e:
            logger.error(f"Error executing command: {e}")
            logger.error(e.stdout)
            logger.error(e.stderr)

    # Verificar tamanho e GPUs disponíveis
    logger.info(torch.cuda.is_available())
    for i in range(torch.cuda.device_count()):
        logger.info(torch.cuda.get_device_properties(i))
