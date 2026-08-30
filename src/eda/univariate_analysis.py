"""
src/eda/univariate_analysis.py

Phase 9a - Univariate distribution diagnostics.

Interprets distribution shape into actionable recommendations for
transformation (Phase 11) and WOE binning (Phase 12).

Author: Vignesh R
Project: Basel III PD Modelling
"""

from operator import is_

import pandas as pd
import numpy as np
from src.ingestion.logger import setup_logger

log = setup_logger()

class UnivariateAnalyzer:
    """Diagnoses distribution shape and flags modelling issues per variable."""

    def __init__(self, df: pd.DataFrame, eda_config: dict, exclude_cols: list = None):
        self.df = df
        self.cfg = eda_config
        self.exclude_cols = exclude_cols or []
        log.info("UnivariateAnalyzer initialised | rows=%d | excluding=%s", len(df), self.exclude_cols)

    def _classify_skews(self, skew_value: float) -> str:
        """Turns a raw skew number into a label using config thresholds."""
        moderate = self.cfg["skew_thresholds"]["moderate"]
        high = self.cfg["skew_thresholds"]["high"]
        abs_skew= abs(skew_value)

        if abs_skew > high:
            return "Highly_Skewed"
        elif abs_skew > moderate:
            return "Moderately_Skewed"
        else:
            return "Approx_Symmetric"

    def _recommend_treatment(self, skew_class, zero_pct, is_near_constant, is_discrete):
        """
        Converts diagnostics into a concrete Phase 11/12 recommendation.
        Order matters: the most severe issue wins."""

        if is_near_constant:
            return "Drop_Candidate - low_variance"
        if is_discrete:
            return "Discrete - consider as categorical"
        if zero_pct > self.cfg["zero_inflation_threshold"] * 100:
            return "SPECIAL_BIN_for_zeros"
        if skew_class == "HIGHLY_SKEWED":
            return "LOG_OR_WINSORISE"
        if skew_class == "MODERATELY_SKEWED":
            return "MONITOR_binning_should_handle"
        return "USE_AS_IS"

    def analyse_numeric(self) -> pd.DataFrame:
        """Distribution diagnostics for every numeric column."""
        log.info("Running univariate diagnostics on numeric columns...")

        numeric_cols = [c for c in self.df.select_dtypes(include = [np.number]).columns if c not in self.exclude_cols]

        rows = []
        for col in numeric_cols:
            series = self.df[col].dropna()
            if series.empty:
                log.warning("Column '%s' is entirely null, skipping.", col)
                continue
            n_unique = series.nunique()
            zero_pct = round((series == 0).mean() * 100, 2)
    
            top_value_share = series.value_counts(normalize = True).iloc[0]
            is_near_constant = top_value_share > self.cfg["near_constant_threshold"]

            # Discrete check : few distinct values, better handled as categories
            is_discrete = n_unique <= self.cfg["low_cardinality_threshold"]

            skew_value = round(series.skew(), 4)
            skew_class = self._classify_skews(skew_value)

            recommendation = self._recommend_treatment(skew_class, zero_pct, is_near_constant, is_discrete)

            rows.append({
                "variable":  col, 
                "n_unique": n_unique,
                "zero_pct": zero_pct,
                "top_value_share": round(top_value_share * 100, 3),
                "skew": skew_value,
                "skew_class": skew_class,
                "is_near_constant": is_near_constant,
                "is_discrete": is_discrete,
                "recommendation": recommendation,
            })

            if recommendation != "USE_AS_IS":
                log.info("Column '%s' with skew_class '%s' flagged for review: %s", col, skew_class, recommendation)

        result = pd.DataFrame(rows)
        log.info("Univariate diagnostics completed | %d numeric columns analyzed", len(result))
        return result

    def analyse_categorical(self) -> pd.DataFrame:
        """Cardinality and concentration diagnostics for categorical columns."""
        log.info("Running univariate diagnostics on categorical columns...")

        cat_cols = [c for c in self.df.select_dtypes(
            include = ["object", "category"]).columns
            if c not in self.exclude_cols
        ]

        rows = []
        for col in cat_cols:
            value_counts = self.df[col].value_counts(dropna=True)
            n_categories = len(value_counts)

            top_share = value_counts.iloc[0]/len(self.df)

            # Rare categories cause unstable WOE estimates in Phase 12 and
            # need grouping into an 'OTHER' bucket.
            rare_threshold = self.cfg["rare_category_threshold"]
            rare_categories = value_counts[value_counts / len(self.df) < rare_threshold]

            if top_share > self.cfg["near_constant_threshold"]:
                recommendation = "DROP_CANDIDATE_low_variance"
            elif n_categories > self.cfg["high_cardinality_threshold"]:
                recommendation = "GROUP_high_cardinality"
            elif len(rare_categories) > 0:
                recommendation = "GROUP_rare_categories"
            else:
                recommendation = "USE_AS_IS"

            rows.append({
                "variable": col,
                "n_categories": int(n_categories),
                "top_category": value_counts.index[0],
                "top_category_pct": round(top_share * 100, 3),
                "n_rare_categories": int(len(rare_categories)),
                "recommendation": recommendation,                
            })

            if recommendation != "USE_AS_IS":
                log.info("  '%s': %d categories, %d rare -> %s",
                         col, n_categories, len(rare_categories), recommendation)

        result = pd.DataFrame(rows)
        log.info("Categorical univariate diagnostics complete | %d variables", len(result))
        return result