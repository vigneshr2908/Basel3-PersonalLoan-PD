"""
src/utils/io_utils.py

Shared helpers for saving phase artefacts to disk.

Every phase produces evidence (profiles, scorecards, metrics) that must be
persisted for model documentation and validation review. This module keeps
that behaviour in ONE place so all phases save consistently.

Author: Vignesh R
Project: Basel III PD Modelling

"""

from pathlib import Path
import pandas as pd

from src.ingestion.logger import setup_logger
log = setup_logger()

def load_raw_data(cfg: dict) -> pd.DataFrame:
    """
    Load the raw modelling dataset defined in config.

    Parameters
    ----------
    cfg : dict
        Project configuration. Expects cfg['data']['raw_path'].

    Returns
    -------
    pd.DataFrame
    """
    raw_path = Path(cfg["data"]["raw_path"])
    log.info("Loading raw data from %s", raw_path)

    if not raw_path.exists():
        log.error("Raw data file not found at %s", raw_path)
        raise FileNotFoundError(f"Raw data not found: {raw_path}")

    df = pd.read_csv(raw_path)
    log.info("Raw data loaded | rows=%d | columns=%d", df.shape[0], df.shape[1])
    return df

def save_dataframe(df: pd.DataFrame, output_dir: str, filename:str) -> Path:
    """
    Save a DataFrame to CSV inside output_dir, creating the directory if needed.

    Parameters
    ----------
    df : pd.DataFrame
        The artefact to persist.
    output_dir : str
        Target directory (e.g. 'outputs/phase08_profiling'), from config.yaml.
    filename : str
        File name including .csv extension.

    Returns
    -------
    Path
        Full path the file was written to.
    """

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=False)

    log.info("Saved DataFrame to %s | rows = %d | columns = %d", out_path, df.shape[0], df.shape[1])
    return out_path

def save_dict_as_csv(data: dict, output_dir: str, filename: str) -> Path:
    """
    Save a flat dictionary as a single-row CSV.

    Used for small summaries (duplicate report, gate status) that aren't
    naturally tabular but still need to be persisted as evidence.
    """
    df = pd.DataFrame([data])
    return save_dataframe(df, output_dir, filename)

