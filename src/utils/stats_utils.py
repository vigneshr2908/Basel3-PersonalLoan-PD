"""
src/utils/stats_utils.py

Shared statistical functions used across EDA (Phase 9) and
feature selection (Phase 12).

Author: Vignesh R
Project: Basel III PD Modelling
"""

import numpy as np
import pandas as pd

from src.ingestion.logger import setup_logger

log = setup_logger()

def calculate_woe_iv(grouped: pd.DataFrame, good_col: str = "n_good", bad_col: str = "n_bad") -> pd.DataFrame:
    """
    Calculate Weight of Evidence and Information Value per bin.

    WOE = ln( %good_in_bin / %bad_in_bin )
    IV contribution = (%good - %bad) * WOE

    In credit risk convention 'bad' = default (target = 1).

    Parameters
    ----------
    grouped : pd.DataFrame
        One row per bin, containing counts of goods and bads.
    good_col, bad_col : str
        Column names holding those counts.

    Returns
    -------
    pd.DataFrame
        Input frame with pct_good, pct_bad, woe, iv_contribution added.
    """
    out = grouped.copy()
    total_good = out[good_col].sum()
    total_bad = out[bad_col].sum()

    # Laplace-style adjustment: a bin with zero bads would make the WOE
    # ratio infinite. Adding 0.5 keeps it finite without materially
    # shifting well-populated bins.

    out['pct_good'] = (out[good_col] + 0.5) / (total_good + 0.5 * len(out))
    out['pct_bad'] = (out[bad_col] + 0.5) / (total_bad + 0.5 * len(out))

    out["woe"] = np.log(out["pct_good"] / out["pct_bad"])
    out["iv_contribution"] = (out["pct_good"] - out["pct_bad"]) * out["woe"]

    out["woe"] = out["woe"].round(4)
    out["iv_contribution"] = out["iv_contribution"].round(6)
    return out

def classify_iv(iv: float, thresholds: dict)-> str:
    """Map a total IV value onto the standard predictive-strength labels."""
    if iv < thresholds["unpredictive"]:
        return "UNPREDICTIVE"
    if iv < thresholds["weak"]:
        return "WEAK"
    if iv < thresholds["medium"]:
        return "MEDIUM"
    if iv < thresholds["strong"]:
        return "STRONG"
    return "SUSPICIOUSLY_STRONG"

def assess_monotonicity(event_rates: list, tolerance: float = 0.002)-> str:
    """
    Classify how default rate moves across ordered bins.

    Returns MONOTONIC_INCREASING / MONOTONIC_DECREASING /
    NEAR_MONOTONIC_* / NON_MONOTONIC.

    Tolerance lets tiny reversals (sampling noise) pass as monotonic.
    """
    rates = [r for r in event_rates if pd.notna(r)]
    if len(rates)<3:
        return "TOO_FEW_BINS"

    diffs = np.diff(rates)
    n_up = int((diffs>tolerance).sum())
    n_down = int((diffs < -tolerance).sum())

    if n_down == 0 and n_up > 0:
        return "Monotonic_Increasing"
    if n_up == 0 and n_down > 0:
        return "Monotonic_Decreasing"

    # Allow a single reversal against a clear dominant direction.
    if n_up > 0 and n_down == 1 and n_up >= 3:
        return "Near_Monotonic_Increasing"
    if n_down > 0 and n_up == 1 and n_down >= 3:
        return "Near_Monotonic_Decreasing"

    return "NON_MONOTONIC"    

