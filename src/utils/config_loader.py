"""
src/utils/config_loader.py

Loads project configuration from config/config.yaml.

Kept separate from io_utils.py because configuration and data are different
concerns: config is small, YAML, read once at startup; data is large, CSV,
read per-phase.

Author: Vignesh R
Project: Basel III PD Modelling
"""

from pathlib import Path
import yaml

from src.ingestion.logger import setup_logger

log = setup_logger()

DEFAULT_CONFIG_PATH = Path("config") / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> dict:
    """
    Load the project configuration YAML into a dictionary.

    Parameters
    ----------
    path : Path
        Location of the config file. Defaults to config/config.yaml.

    Returns
    -------
    dict
        Parsed configuration.

    Raises
    ------
    FileNotFoundError
        If the config file does not exist.
    """
    path = Path(path)

    if not path.exists():
        log.error("Config file not found at %s", path)
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    log.info("Configuration loaded from %s | sections=%s", path, list(cfg.keys()))
    return cfg