"""
Central logging configuration.

Author: Vignesh R
Project: Basel III PD Modelling
"""
from pathlib import Path
import logging

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

LOG_FILE = LOG_DIR / "project.log"

def setup_logger()-> logging.Logger:
    """
    Configure project logger.
    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger("Basel_PD")
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )

        file_handler = logging.FileHandler(LOG_FILE)
        file_handler.setFormatter(formatter)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

    return logger

if __name__ == "__main__":
    log = setup_logger()
    log.info("Starting Basel III PD pipeline")
    log.warning("Missing values found in column 'income'")
    log.error("Failed to load dataset")
    