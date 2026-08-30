"""
src/eda/target_analysis.py

Phase 9a - Target variable analysis.

Establishes the observed default (event) rate and class balance, which
anchor PD calibration (Phase 16) and model evaluation (Phase 15).

Author: Vignesh R
Project: Basel III PD Modelling
"""

import pandas as pd
from src.ingestion.logger import setup_logger

log = setup_logger()

class TargetAnalyzer:
    """
    Analyses the binary target variable for prevalence, class balance & segment rates.
    
    """
    def __init__(self, df:pd.DataFrame, target:str):
        self.df = df
        self.target = target
        log.info("TargetAnalyzer initialized | target = '%s' | rows = '%d'", target, len(df))

        if target not in df.columns:
            log.error("Target column '%s' not found in dataframe", target)
            raise KeyError(f"Target column '{target}' not found .")

        unique_values = sorted(df[target].dropna().unique().tolist())
        if not set(unique_values).issubset({0,1}):
            log.error("Target '%s' is not binary 0/1. Found values: %s", target, unique_values)
            raise ValueError(f"Target must be binary 0/1, found {unique_values}")

    def target_summary(self)-> dict:
        """ Overall event rate and class balance"""
        log.info("Computing target summary")

        total = len(self.df)
        n_defaults = int(self.df[self.target].sum())
        n_non_defaults = total - n_defaults
        event_rate = n_defaults / total

        # Imbalance Ratio : How many non-defaults per default. 
        imbalance_ratio = round(n_non_defaults / n_defaults,2) if n_defaults > 0 else None

        if event_rate < 0.01:
            balance_assessment = "Severely_Imbalanced"
        elif event_rate < 0.05:
            balance_assessment = "Highly_Imbalanced"
        elif event_rate < 0.2:
            balance_assessment = "Moderately_Imbalanced"
        else:
            balance_assessment = "Balanced"

        summary = {
            "total_records": total,
            "defaults": n_defaults,
            "non_defaults": n_non_defaults,
            "event_rate": round(event_rate,6),
            "event_rate_pct": round(event_rate*100,2),
            "imbalance_ratio": imbalance_ratio,
            "balance_assessment": balance_assessment
        }

        log.info("Target Summary: %s", summary)
        return summary

    def event_rate_by_segment(self, segment_cols: list) -> pd.DataFrame:
        """
        Default rate broken down by each categorical segment.

        This is the first genuine signal check: if default rate is flat across
        every category of a variable, that variable carries no information
        about default and is a candidate for dropping in Phase 12.
        """
        log.info("Computing event rate by segment for %d columns...", len(segment_cols))
        rows = []

        for col in segment_cols:
            if col not in self.df.columns:
                log.warning("Segment column '%s' not found in dataframe. Skipping.", col)
                continue

            grouped = self.df.groupby(col, observed=True)[self.target].agg(['count', 'sum'])
            grouped["event_rate_pct"] = round(grouped["sum"] / grouped["count"] * 100, 3)

            for category, row in grouped.iterrows():
                rows.append({
                    "segment_column": col,
                    "segment_value": category,
                    "count": int(row["count"]),
                    "defaults": int(row["sum"]),
                    "event_rate_pct": row["event_rate_pct"]
                })

            # spread = max minus min default rate across categories of this segment. A wide
            # spread means the variable separates good from bad borrowers.
            spread = grouped["event_rate_pct"].max() - grouped["event_rate_pct"].min()
            log.info("Segment '%s' | Spread in event rate across categories: %.3f%%", col, spread)

        result = pd.DataFrame(rows)
        log.info("Event rate by segment computed for %d columns", len(segment_cols))
        return result

    