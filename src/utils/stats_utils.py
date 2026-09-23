"""
src/utils/stats_utils.py

Shared statistical functions used across EDA (Phase 9) and
feature selection (Phase 12).

Author: Vignesh R
Project: Basel III PD Modelling
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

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

def calculate_vif(df: pd.DataFrame, columns:list)-> pd.DataFrame:
    """
    Variance Inflation Factor for each numeric column.

    VIF_i = 1 / (1 - R2_i), where R2_i comes from regressing column i on
    all other columns. Computed here as the diagonal of the inverted
    correlation matrix, which is mathematically equivalent and avoids
    fitting N separate regressions.

    Interpretation: VIF = 1 means no collinearity; VIF > 5 is commonly
    treated as problematic; VIF > 10 as severe.
    """
    subset = df[columns].dropna()
    # calculating correlation matrix
    corr = subset.corr(method= "pearson").values

    # Invert the correlation matrix
    try:
        inverse_corr = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        # Perfect collinearity makes the matrix singular. The pseudo-inverse
        # still returns usable (very large) VIFs instead of crashing.
        log.warning("Correlation matrix is singular; using pseudo-inverse for VIF.")
        inverse_corr = np.linalg.pinv(corr)

    vif_values = np.diag(inverse_corr)

    return pd.DataFrame({
        "variable":columns,
        "VIF": np.round(vif_values, 4)
    }).sort_values("vif", ascending=False).reset_index(drop=True)

def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """
    Cramer's V: association between two categorical variables, scaled 0-1.

    Built on the chi-square statistic, then bias-corrected (Bergsma-Wicher)
    because raw Cramer's V is inflated when either variable has many
    categories relative to sample size.
    """
    # Creating a contingency table. Explains how frequently each combination occurs.
    contingency = pd.crosstab(x,y)

    # Cramer's V requires atleast 2 rows and 2 columns
    if contingency.shape[0] < 2 or contingency.shape[1] < 2:
        return 0.0

    observed = contingency.values # Converting to numpy arrays
    n = observed.sum() # total number of observations

    row_totals = observed.sum(axis= 1, keepdims= True)
    col_totals = observed.sum(axis= 0, keepdims=True)

    # Expected Counts
    expected = row_totals @ col_totals / n # @ means matrix multiplication

    # Calculate chi-square
    # measures how far the observed table is from what we'd expect if the variables were independent.
    chi2 = ((observed - expected) ** 2 / expected).sum()

    # if chi2 ~ 0, weak evidence of associateion between variables
    # if chi2 is large, evidence of association becomes large

    # Convert chi-square to phi2, This normalizes the chi-square statistic by sample size.
    phi2 = chi2 / n
    r, k = contingency.shape

    # Bias correction
    phi2_corrected = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corrected = r - (r - 1) ** 2 / (n - 1)
    k_corrected = k - (k - 1) ** 2 / (n - 1)

    denominator = min(k_corrected - 1, r_corrected - 1)
    if denominator <= 0:
        return 0.0

    return round(float(np.sqrt(phi2_corrected / denominator)), 4)    

def test_numeric_association(series: pd.Series, target: pd.Series, alpha: float = 0.05) -> dict:
    """ Purpose: test whether a numerical feature behaves differently between defaulters and non-defaulters using Mann–Whitney U. """
    group0 = series[target == 0].dropna()
    group1 = series[target == 1].dropna()

    if len(group0) < 5 or len(group1) < 5:
        return {"statistic": None, "p_value": None, "significant": None,
                "note": "Insufficient sample"}

    stat, p_value = scipy_stats.mannwhitneyu(group0, group1, alternative= "two-sided")
    return {"statistic": round(float(stat), 2), "p_value": round(float(p_value), 6),
            "significant": bool(p_value < alpha)}

def test_categorical_association(series, target, alpha=0.05):
    "Purpose: test whether a categorical variable is associated with default using Chi-square."

    contingency = pd.crosstab(series, target)
    if contingency.shape[0] < 2:
        return {"statistic": None, "p_value": None, "significant": None,
                "note": "insufficient_categories"}

    chi2, p_value, dof, _ = scipy_stats.chi2_contingency(contingency)
    return {"statistic": round(float(chi2), 2), "p_value": round(float(p_value), 6),
            "dof": int(dof), "significant": bool(p_value < alpha)}

def test_normality(series, sample_cap = 5000, alpha = 0.05):
    "Purpose: determine whether a numerical feature is consistent with a normal distribution using the Shapiro–Wilk test."

    s = series.dropna()
    if len(s) > sample_cap:
        s = s.sample(sample_cap, random_state=42)
    """
    Because with extremely large datasets, Shapiro-Wilk can detect tiny deviations from normality and 
    return extremely small p-values even when the deviation is practically unimportant.
    """

    stat, p_value = scipy_stats.shapiro(s)
    return {"statistic": round(float(stat), 4), "p_value": round(float(p_value), 6),
            "is_normal": bool(p_value >= alpha), "n_tested": len(s)}

def wilson_confidence_interval(successes: int, n: int, confidence: float = 0.95) -> tuple:
    """
    Wilson score interval for a binomial proportion (here, a bin's default
    rate). Preferred over the normal approximation because it stays valid
    for small n and for proportions near 0 or 1 - exactly the conditions
    in thin bins.
    """
    if n == 0:
        return (None, None)

    z = scipy_stats.norm.ppf(1 - (1 - confidence) / 2)
    p = successes / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    margin = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denominator

    return (round(max(0, center - margin) * 100, 3), round(min(1, center + margin) * 100, 3))