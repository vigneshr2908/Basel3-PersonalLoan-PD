"""
src/eda/statistical_tests.py

Phase 10 - Statistical Analysis: hypothesis testing, normality testing,
and confidence intervals underneath the Phase 9 findings.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import numpy as np
import pandas as pd

from src.ingestion.logger import setup_logger
from src.utils.stats_utils import(
    test_categorical_association, test_normality,
    test_numeric_association, wilson_confidence_interval
)

log = setup_logger()

class StatisticalTester:
    """Runs formal hypothesis and normality tests, and CIs on bin event rates.""" 

    def __init__(self, df: pd.DataFrame, target: str, config: dict, exclude_cols: list=None):
        self.df = df
        self.target = target
        self.alpha = config["significance_level"]
        self.sample_cap = config["normality_sample_cap"]
        self.confidence = config["confidence_level"]
        self.exclude_cols = (exclude_cols or []) + [target]

        log.info("StatisticalTester initialised | alpha=%.2f | confidence=%.2f",
                 self.alpha, self.confidence)

    def hypothesis_tests(self)-> pd.DataFrame:
        "Test every feature to determine whether it has a statistically significant relationship with default."
        log.info("Running hypothesis tests (Mann-Whitney U & Chi-Square)... ")

        rows = []
        target_series = self.df[self.target]

        for col in self.df.columns:
            if col in self.exclude_cols:
                continue

            is_numeric = pd.api.types.is_numeric_dtype(self.df[col])
            if is_numeric:
                result = test_numeric_association(self.df[col], target_series, self.alpha)
                test_name = "Mann-Whitney-U"
            else:
                result = test_categorical_association(self.df[col], target_series, self.alpha)
                test_name = "Chi-square"

            rows.append({'variable': col, "test": test_name, **result})
            if result.get("significant") is False:
                log.warning("  '%s': NOT statistically significant (p=%s)",
                           col, result.get("p_value"))

        result_df = pd.DataFrame(rows)
        n_sig = int(result_df["significant"].sum())

        log.info("Hypothesis testing complete | %d/%d variables significant at alpha=%.2f",
                 n_sig, len(result_df), self.alpha)
        return result_df

    def normality_tests(self)-> pd.DataFrame:
        "Run Shapiro-Wilk on every numerical predictor for the normality test"

        log.info("Running normality tests (Shapiro-Wilk)...")
        rows = []

        numeric_cols = [c for c in self.df.select_dtypes(include=[np.number]).columns
                        if c not in self.exclude_cols]

        for col in numeric_cols:
            result = test_normality(self.df[col], self.sample_cap, self.alpha)
            rows.append({"variable": col, **result})
            log.info("  '%s': is_normal=%s (p=%.6f, n=%d)",
                     col, result["is_normal"], result["p_value"], result["n_tested"])

        result_df = pd.DataFrame(rows)
        log.info("Normality testing complete | %d variables tested", len(result_df))
        return result_df       

    def bin_confidence_intervals(self, bin_detail):
        """
        Wilson confidence interval on every bin's event rate, using the
        bin_detail table already produced in Phase 9b.
        """
        log.info("Computing confidence intervals on bin event rates...")
        result = bin_detail.copy()

        cis = result.apply( lambda row: wilson_confidence_interval(
                int(row["n_bad"]),
                int(row["n_records"]),
                self.confidence), axis=1 )        

        result["ci_lower_pct"] = [c[0] for c in cis]
        result["ci_upper_pct"] = [c[1] for c in cis]
        result["ci_width_pp"] = round(result["ci_upper_pct"] - result["ci_lower_pct"], 3)

        wide_threshold = result["ci_width_pp"].quantile(0.75)
        n_wide = int((result["ci_width_pp"] > wide_threshold).sum())

        log.info("Confidence intervals complete | %d/%d bins have wide CI (top quartile)",
                 n_wide, len(result))
        return result
            

        