"""
src/preprocessing/data_quality.py

Phase 8 - Step 3: Data Quality Assessment.

Judges the profiled data against explicit business rules from
config.yaml (data_quality block): mandatory columns, domain bounds,
statistical outliers, cross-field logical consistency.
Produces one DQ scorecard + an overall PASS/FAIL gate.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import pandas as pd
import numpy as np

from src.ingestion.logger import setup_logger

log = setup_logger()


class DataQualityChecker:
    """Runs rule-based data quality checks and builds a DQ scorecard."""

    def __init__(self, df: pd.DataFrame, dq_config: dict):
        """
        Parameters
        ----------
        df : pd.DataFrame
            Dataset to assess.
        dq_config : dict
            The `data_quality` block from config.yaml (bounds,
            mandatory_columns, outlier_iqr_multiplier).
        """
        self.df = df
        self.cfg = dq_config
        self.n = len(df)
        self._rule_results = []
        log.info("DataQualityChecker initialised | rows=%d | columns=%d", self.n, df.shape[1])

    def _record_rule(self, rule_name, column, n_checked, n_violations, severity):
        """Appends one rule's outcome to the running scorecard, and logs it
        at WARNING if there are violations, INFO otherwise."""
        pct = round((n_violations / n_checked * 100), 4) if n_checked else 0.0
        self._rule_results.append({
            "rule": rule_name,
            "column": column,
            "records_checked": n_checked,
            "violations": n_violations,
            "violation_pct": pct,
            "severity": severity,
        })
        if n_violations > 0:
            log.warning(
                "Rule '%s' on '%s': %d/%d violations (%.4f%%) [%s]",
                rule_name, column, n_violations, n_checked, pct, severity,
            )
        else:
            log.info(
                "Rule '%s' on '%s': 0 violations [%s]",
                rule_name, column, severity,
            )

    def check_mandatory_columns(self):
        """CRITICAL: mandatory columns (per config) must have zero nulls."""
        log.info("Checking mandatory (non-nullable) columns...")
        for col in self.cfg.get("mandatory_columns", []):
            if col not in self.df.columns:
                log.error("Mandatory column '%s' is MISSING from the dataset entirely.", col)
                self._record_rule("mandatory_column_present", col, self.n, self.n, "CRITICAL")
                continue
            n_missing = int(self.df[col].isna().sum())
            self._record_rule("mandatory_column_not_null", col, self.n, n_missing, "CRITICAL")

    def check_duplicates(self, primary_key: str):
        """CRITICAL: the primary key must be unique.

        Duplicate keys would double-count borrowers in the observed default
        rate and, downstream, in RWA — so this fails the gate outright.
        """
        log.info("Checking primary key uniqueness on '%s'...", primary_key)

        if primary_key not in self.df.columns:
            log.error("Primary key column '%s' not found in dataset.", primary_key)
            self._record_rule("primary_key_present", primary_key, self.n, self.n, "CRITICAL")
            return

        n_duplicates = int(self.df.duplicated(subset=[primary_key], keep=False).sum())
        self._record_rule("duplicate_primary_key", primary_key, self.n, n_duplicates, "CRITICAL")

    def check_bounds(self):
        """HIGH: domain bound checks (min/max or allowed-set) from config."""
        log.info("Checking domain bounds against config thresholds...")
        bounds = self.cfg.get("bounds", {})
        for col, rule in bounds.items():
            if col not in self.df.columns:
                continue
            series = self.df[col]
            checked = int(series.notna().sum())

            if "allowed" in rule:
                violations = int((~series.isin(rule["allowed"])).sum())
            else:
                mask = pd.Series(False, index=series.index)
                if "min" in rule:
                    mask |= series < rule["min"]
                if "max" in rule:
                    mask |= series > rule["max"]
                violations = int(mask.sum())

            self._record_rule("bound_check", col, checked, violations, "HIGH")

    def check_outliers_iqr(self):
        """MEDIUM: statistical outliers via the IQR (Tukey fence) method."""
        log.info("Checking statistical outliers (IQR method)...")
        multiplier = self.cfg.get("outlier_iqr_multiplier", 1.5)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            series = self.df[col].dropna()
            if series.empty:
                continue
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            n_out = int(((series < lower) | (series > upper)).sum())
            self._record_rule("statistical_outlier_iqr", col, len(series), n_out, "MEDIUM")

    def check_logical_consistency(self):
        """HIGH/MEDIUM: cross-field rules that a single-column bound can't
        express, because they check a relationship between two columns."""
        log.info("Checking cross-field logical consistency...")

        # A borrower can't have been employed longer than plausible given
        # their age (assume earliest working age ~16).
        if {"age", "employment_length_yrs"}.issubset(self.df.columns):
            mask = (self.df["age"] - self.df["employment_length_yrs"]) < 16
            self._record_rule(
                "age_vs_employment_length", "age,employment_length_yrs",
                self.n, int(mask.sum()), "HIGH",
            )

        # Credit history can't be longer than the borrower's age.
        if {"age", "credit_history_length_yrs"}.issubset(self.df.columns):
            mask = self.df["credit_history_length_yrs"] > self.df["age"]
            self._record_rule(
                "credit_history_vs_age", "age,credit_history_length_yrs",
                self.n, int(mask.sum()), "HIGH",
            )

        # A specific account can't be older than the borrower's whole
        # credit history.
        if {"account_age_years", "credit_history_length_yrs"}.issubset(self.df.columns):
            mask = self.df["account_age_years"] > self.df["credit_history_length_yrs"]
            self._record_rule(
                "account_age_vs_credit_history", "account_age_years,credit_history_length_yrs",
                self.n, int(mask.sum()), "MEDIUM",
            )

    def run_full_dq_assessment(self, primary_key: str) -> pd.DataFrame:
        """Runs every check and returns the combined DQ scorecard."""
        log.info("=== Starting full Data Quality assessment ===")
        self._rule_results = []

        self.check_mandatory_columns()
        self.check_duplicates(primary_key)          # <-- new line
        self.check_bounds()
        self.check_outliers_iqr()
        self.check_logical_consistency()

        scorecard = pd.DataFrame(self._rule_results)
        n_critical = int(
            (scorecard["severity"].eq("CRITICAL") & scorecard["violations"].gt(0)).sum()
        )
        log.info(
            "=== DQ assessment complete: %d rules evaluated, %d CRITICAL breach(es) ===",
            len(scorecard), n_critical,
        )
        return scorecard

    def overall_dq_status(self, scorecard: pd.DataFrame) -> str:
        """Any CRITICAL breach with violations > 0 fails the gate and blocks
        progression to Phase 9 until remediated. HIGH/MEDIUM issues don't
        block; they get logged as treatment items for Phase 11."""
        critical_breaches = scorecard[
            (scorecard["severity"] == "CRITICAL") & (scorecard["violations"] > 0)
        ]
        status = "FAIL" if len(critical_breaches) > 0 else "PASS"
        log.info("Overall DQ gate status: %s", status)
        return status

        