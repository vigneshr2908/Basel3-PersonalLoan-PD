"""
src/preprocessing/data_profiler.py
 
Phase 8 - Step 2: Data Profiling.
 
Answers descriptive (not judgmental) questions about the raw dataset:
structure, distributions, category concentration, duplicates.
 
Author: Vignesh R
Project: Basel III PD Modelling
"""
import pandas as pd
import numpy as np

from src.ingestion.logger import setup_logger

log = setup_logger()

class DataProfiler:
    """ Profiles a pandas dataframe and provides descriptive statistics and insights about the dataset.

    """

    def __init__(self,df: pd.DataFrame, primary_key: str):
        self.df = df
        self.primary_key = primary_key

        log.info(
            "DataProfiler initialized | rows = %d | columns = %d" ,
            self.df.shape[0], self.df.shape[1]
        )

    def structural_profile(self) -> pd.DataFrame:
        """One row per column: dtyppe, nulls, cardinality"""

        log.info("Generating structural profile of the dataset")
        n_rows = len(self.df)
        rows = []

        for col in self.df.columns:
            series = self.df[col]
            rows.append({
                "column": col,
                "dtype": str(series.dtype),
                "null_count": int(series.isnull().sum()),
                "null_pct": round(series.isnull().mean() * 100, 2),
                "n_unique": int(series.nunique(dropna=True)),
            })

        result = pd.DataFrame(rows)
        log.info("Structural profile generated | rows = %d | columns = %d", result.shape[0], result.shape[1])
        return result

    def statistical_profile(self) -> pd.DataFrame:
        """One row per column: mean, std, min, max, quantiles"""

        log.info("Generating statistical profile of the dataset")
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        rows = []

        for col in numeric_cols:
            series = self.df[col].dropna()
            if series.empty:
                log.warning("Column %s is empty after dropping NaNs. Skipping statistical profile for this column.", col)
                continue
            rows.append({
                "column": col,
                "mean": round(series.mean(), 2),
                "std": round(series.std(),4),
                "min": round(series.min(), 2),
                "25%": round(series.quantile(0.25), 2),
                "50%": round(series.median(), 2),
                "75%": round(series.quantile(0.75), 2),
                "max": round(series.max(), 2)
            })

        result = pd.DataFrame(rows)
        log.info("Statistical profile complete for %d numeric columns", len(numeric_cols))
        return result

    def categorical_profile(self, top_n: int = 5) -> pd.DataFrame:
        """Cardinality and top-category concentration for text columns."""
        log.info("Running categorical profile...")
        cat_cols = self.df.select_dtypes(include=["object", "category"]).columns.tolist()
        rows = []
 
        for col in cat_cols:
            value_counts = self.df[col].value_counts(dropna=True)
            top_value = value_counts.index[0]
            top_pct = round(value_counts.iloc[0] / len(self.df) * 100, 2)
            rows.append({
                "column": col,
                "n_categories": int(value_counts.shape[0]),
                "top_category": top_value,
                "top_category_pct": top_pct,
            })
 
        result = pd.DataFrame(rows)
        log.info("Categorical profile complete for %d columns", len(result))
        return result
 
    def duplicate_report(self) -> dict:
        """Checks for duplicate primary keys, which would double-count
        borrowers in default-rate and capital calculations downstream."""
        log.info("Checking duplicates on primary key '%s'...", self.primary_key)
        dup_mask = self.df.duplicated(subset=[self.primary_key], keep=False)
        report = {
            "duplicate_key_rows": int(dup_mask.sum()),
            "duplicate_key_pct": round(dup_mask.mean() * 100, 4),
        }
        if report["duplicate_key_rows"] > 0:
            log.warning("Found %d duplicate primary key rows!", report["duplicate_key_rows"])
        else:
            log.info("No duplicate primary keys found.")
        return report
 
    def run_full_profile(self) -> dict:
        """Runs all profiling steps and returns everything in one bundle."""
        log.info("=== Starting full data profiling run ===")
        bundle = {
            "structural": self.structural_profile(),
            "statistical": self.statistical_profile(),
            "categorical": self.categorical_profile(),
            "duplicates": self.duplicate_report(),
        }
        log.info("=== Full data profiling run complete ===")
        return bundle