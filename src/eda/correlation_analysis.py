"""
src/eda/correlation_analysis.py

Phase 9c - Correlation & multicollinearity analysis.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import numpy as np
import pandas as pd

from src.ingestion.logger import setup_logger
from src.utils.stats_utils import calculate_vif, cramers_v

log = setup_logger()

class CorrelationAnalyzer:
    """Detects redundancy between features: pairwise correlation, VIF,
    and categorical association."""
    def __init__(self, df:pd.DataFrame, eda_config: dict,
                 exclude_cols: list = None, iv_lookup: dict = None):
        self.df = df
        self.cfg = eda_config["correlation"]
        self.exclude_cols = exclude_cols or []
        self.iv_lookup = iv_lookup or {}

        self.numeric_cols = [
            c for c in df.select_dtypes(include= [np.number]).columns
            if c not in self.exclude_cols
        ]
        self.categorical_cols = [
            c for c in df.select_dtypes(include= ['object', 'category']).columns
            if c not in self.exclude_cols
        ]

        log.info("CorrelationAnalyzer initialised | numeric=%d | categorical=%d",
                 len(self.numeric_cols), len(self.categorical_cols))   

    def correlation_matrix(self)-> pd.DataFrame:
        """Full pairwise correlation matrix for numeric features."""
        method = self.cfg['method']
        log.info("Computing %s correlation matrix...", method)
        matrix = self.df[self.numeric_cols].corr(method= method).round(4)
        log.info("Correlation matrix complete | %dx%d", *matrix.shape)
        return matrix
        
    def high_correlation_pairs(self, matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Extract variable pairs exceeding the correlation threshold, with a
        keep/drop recommendation based on which has the higher IV.
        """
        threshold = self.cfg['high_correlation_threshold']
        log.info("Extracting pairs with |correlation| >= %.2f ...", threshold)

        # Take only the upper triangle so each pair appears once, not twice,
        # and the diagonal (self-correlation = 1.0) is excluded.
        upper = matrix.where(np.triu(np.ones(matrix.shape), k=1).astype(bool))

        rows = []
        for var1 in upper.columns:
            for var2 in upper.index:
                value = upper.loc[var2, var1]

                if pd.isna() or abs(value) < threshold:
                    continue

                iv1 = self.iv_lookup.get(var1, 0.0)
                iv2 = self.iv_lookup.get(var2, 0.0)

                keep, drop = (var1, var2) if iv1>= iv2 else (var2, var1)

                rows.append({
                    "variable_1": var1,
                    "variable_2": var2,
                    "correlation": round(value, 4),
                    "iv_variable_1": round(iv1, 4),
                    "iv_variable_2": round(iv2, 4),
                    "recommend_keep": keep,
                    "recommend_drop": drop,                    
                })
                log.warning("High correlation | %s <-> %s = %.4f | keep '%s'",
                            var1, var2, value, keep)            

        result = pd.DataFrame(rows)
        if not result.empty:
            result = result.reindex(
                result["correlation"].abs().sort_values(ascending=False).index
            ).reset_index(drop=True)
        log.info("Found %d high-correlation pair(s)", len(result))
        return result           

    def vif_analysis(self)-> pd.DataFrame:
        """VIF per numeric variable, with a severity flag."""
        log.info("Computing Variance Inflation Factors...")

        threshold = self.cfg["vif_threshold"]
        vif_df = calculate_vif(self.df, self.numeric_cols)

        # Assign Severity
        vif_df["severity"] = np.where(vif_df["vif"] >= 10, "SEVERITY",
                                      np.where(vif_df['vif'] >= threshold, "HIGH", "Acceptable"))

        # Count flagged variables
        n_flagged = int((vif_df["severity"] != "Acceptable").sum())

        # Log flagged variables
        for _, row in vif_df[vif_df["severity"] != "ACCEPTABLE"].iterrows():
            log.warning("High VIF | %s = %.2f [%s]",
                        row["variable"], row["vif"], row["severity"])
        log.info("VIF analysis complete | %d/%d variables flagged",
                 n_flagged, len(vif_df))
        return vif_df

    def categorical_association(self) -> pd.DataFrame:
        """Cramer's V for every pair of categorical variables."""
        log.info("Computing Cramer's V for categorical pairs...")
        threshold = self.cfg["cramers_v_threshold"]
        rows = []           

        for i, var1 in enumerate(self.categorical_cols):
            for var2 in self.categorical_cols[i+1]:
                v = cramers_v(self.df[var1], self.df[var2])           
                flag = "HIGH_ASSOCIATION" if v >= threshold else "ACCEPTABLE"

                rows.append({
                    "variable_1": var1,
                    "variable_2": var2,
                    "cramers_v": v,
                    "assessment": flag,
                })
                if flag == "HIGH_ASSOCIATION":
                    log.warning("High categorical association | %s <-> %s = %.4f",
                                var1, var2, v)

        result = pd.DataFrame(rows)
        if not result.empty:
            result = result.sort_values("cramers_v", ascending=False).reset_index(drop=True)
        log.info("Categorical association complete | %d pair(s) evaluated", len(result))
        return result