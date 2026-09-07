"""
src/eda/bivariate_analysis.py

Phase 9b - Bivariate analysis: every feature against the target.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import numpy as np
import pandas as pd

from src.ingestion.logger import setup_logger
from src.utils.stats_utils import calculate_woe_iv, classify_iv, assess_monotonicity

log = setup_logger()

class BivariateAnalyzer:
    """Relates each feature to the target: binned event rates, monotonicity, IV."""
    def __init__(self, df: pd.DataFrame, target:str, eda_config: dict, exclude_cols: list = None):
        self.df = df
        self.target = target
        self.cfg = eda_config
        self.exclude_cols = (exclude_cols or []) + [target]
        self.n_bins = eda_config["bivariate"]["n_bins"]
        self.tolerance = eda_config["bivariate"]["monotonicity_tolerance"]
        log.info("BivariateAnalyzer initialised | target='%s' | bins=%d",
                 target, self.n_bins)

    def _bin_numeric(self, series: pd.Series) -> pd.Series:
        """
        Bin a numeric column into quantile groups.

        Uses qcut (equal-count bins) rather than cut (equal-width) because 
        equal-width bins on skewed data leave most bins nearly empty.
        duplicates='drop' handles columns where quantile edges collide
        (common in zero-inflated variables).
        """

        n_unique = series.nunique()
        if n_unique <= self.n_bins:
            return series.astype(str)
        try:
            return pd.qcut(series, q=self.n_bins, duplicates= "drop")
        except ValueError:
            log.warning("qcut failed for a column; falling back to rank-based binning.")
            return pd.qcut(series.rank(method="first"), q=self.n_bins,
                           duplicates="drop")

    def _event_table(self, binned: pd.Series, variable:str)-> pd.DataFrame:
        """Build a per-bin table of counts, event rate, WOE and IV."""
        tmp = pd.DataFrame({"bin": binned, "target": self.df[self.target]})

        grouped = tmp.groupby("bin", observed=True)["target"].agg( 
                    n_records="count", n_bad="sum").reset_index()

        # Calculate Good
        grouped["n_good"] = (grouped["n_records"] - grouped["n_bad"])
        grouped['event_rate_pct'] = round(grouped["n_bad"]/ grouped["n_records"] * 100, 3)
        grouped['pct_of_total'] = round(grouped['n_records']/ len(self.df) * 100, 3)

        # Calculate WoE
        grouped  = calculate_woe_iv(grouped)
        grouped.insert(0, "variable", variable)
        grouped["bin"] = grouped['bin'].astype('str')
        return grouped

    def analyse(self) -> tuple:
        """
        Run bivariate analysis on every feature.

        Returns
        -------
        (bin_detail, variable_summary) : tuple of DataFrames
            bin_detail       - one row per (variable, bin)
            variable_summary - one row per variable with IV and monotonicity
        """
        log.info("=== Starting bivariate analysis ===")

        feature_cols = [c for c in self.df.columns if c not in self.exclude_cols] 
        detail_frames = []
        summary_rows = []

        for col in feature_cols:
            series = self.df[col]
            is_numeric = pd.api.types.is_numeric_dtype(series)

            binned = self._bin_numeric(series) if is_numeric else series.astype(str)
            table = self._event_table(binned, col)
            detail_frames.append(table)

            total_iv = round(table['iv_contribution'].sum(), 6)
            iv_class = classify_iv(total_iv,self.cfg['iv_thresholds'])

            if is_numeric:
                monotonicity = assess_monotonicity(
                    table["event_rate_pct"].tolist(), self.tolerance * 100
                )
            else:
                monotonicity = "Not_Applicable_Categorical"

            spread = round(
                table["event_rate_pct"].max() - table["event_rate_pct"].min(), 3
            )

            summary_rows.append({
                "variable": col,
                "type": "numeric" if is_numeric else "categorical",
                "n_bins": len(table),
                "iv": total_iv,
                "iv_class": iv_class,
                "monotonicity": monotonicity,
                "event_rate_spread_pp": spread,
                "min_bin_pct": round(table["pct_of_total"].min(), 3),
            })

            log.info("  %-28s | IV=%.4f (%s) | %s | spread=%.2fpp", 
                     col, total_iv, iv_class, monotonicity, spread )  

        bin_detail = pd.concat(detail_frames, ignore_index=True)
        variable_summary = pd.DataFrame(summary_rows).sort_values(
            "iv", ascending=False
        ).reset_index(drop=True)

        log.info("=== Bivariate analysis complete | %d variables ===",
                 len(variable_summary))
        return bin_detail, variable_summary          
        