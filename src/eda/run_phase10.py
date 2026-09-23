"""
src/eda/run_phase10.py

Phase 10 runner: Statistical Analysis.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import pandas as pd

from src.ingestion.logger import setup_logger
from src.ingestion.data_loader import load_raw_data
from src.eda.statistical_tests import StatisticalTester
from src.utils.io_utils import save_dataframe

log = setup_logger()


def run_phase10(cfg: dict, df: pd.DataFrame = None, bin_detail: pd.DataFrame = None) -> dict:
    """
    Execute Phase 10: hypothesis tests, normality tests, and confidence
    intervals on the Phase 9b bin event rates.

    bin_detail is the Phase 9b output - if not supplied (standalone run),
    confidence intervals are skipped since there is nothing to compute them on.
    """
    log.info("########## PHASE 10: STATISTICAL ANALYSIS - START ##########")
    if df is None:
        df = load_raw_data(cfg)

    target = cfg["dataset"]["target"]
    primary_key = cfg["dataset"]["primary_key"]
    output_dir = cfg["reports"]["phase10_directory"]

    tester = StatisticalTester(df, target=target, config=cfg["statistical_analysis"],
                               exclude_cols=[primary_key])

    hypothesis_results = tester.hypothesis_tests()
    normality_results = tester.normality_tests()

    save_dataframe(hypothesis_results, output_dir, "hypothesis_tests.csv")
    save_dataframe(normality_results, output_dir, "normality_tests.csv")

    ci_results = None
    if bin_detail is not None:
        ci_results = tester.bin_confidence_intervals(bin_detail)
        save_dataframe(ci_results, output_dir, "bin_confidence_intervals.csv")
    else:
        log.warning("No Phase 9b bin_detail supplied; skipping confidence intervals.")

    _print_summary_10(hypothesis_results, normality_results, ci_results, output_dir)
    log.info("########## PHASE 10: STATISTICAL ANALYSIS - END ##########")
    return {"hypothesis_tests": hypothesis_results, "normality_tests": normality_results,
            "bin_confidence_intervals": ci_results}


def _print_summary_10(hypothesis_results, normality_results, ci_results, output_dir):
    """Console summary of Phase 10."""
    not_significant = hypothesis_results[hypothesis_results["significant"] == False]
    non_normal = normality_results[normality_results["is_normal"] == False]

    print("\n" + "=" * 88)
    print("PHASE 10 SUMMARY - STATISTICAL ANALYSIS")
    print("=" * 88)
    print(f"Variables hypothesis-tested : {len(hypothesis_results)}")
    print(f"  NOT statistically significant (p>=0.05): {len(not_significant)}")
    print(f"Numeric variables normality-tested: {len(normality_results)}")
    print(f"  Confirmed non-normal (p<0.05)          : {len(non_normal)}")
    if ci_results is not None:
        wide = ci_results[ci_results["ci_width_pp"] > ci_results["ci_width_pp"].quantile(0.75)]
        print(f"Bins with wide confidence intervals (top quartile): {len(wide)}")
    print(f"Artefacts written to        : {output_dir}/")
    print("=" * 88)

    if not not_significant.empty:
        print("\nVARIABLES NOT STATISTICALLY SIGNIFICANT")
        print("-" * 88)
        print(not_significant[["variable", "test", "p_value"]].to_string(index=False))
    print()