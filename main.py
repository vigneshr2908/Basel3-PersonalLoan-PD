"""
main.py

Phase 8 - Data Profiling & Data Quality Assessment.

Pipeline:
    1. Load config and raw dataset
    2. Run DataProfiler   -> structural / statistical / categorical / duplicates
    3. Run DataQualityChecker -> DQ scorecard + PASS/FAIL gate
    4. Persist all artefacts to outputs/phase08_profiling/
    5. Print a run summary

Run:
    python main.py

Author: Vignesh R
Project: Basel III PD Modelling
"""

import sys
import pandas as pd
import yaml

from src.ingestion.logger import setup_logger
from src.preprocessing.data_profiler import DataProfiler
from src.preprocessing.data_quality import DataQualityChecker
from src.utils.config_loader import load_config
from src.utils.io_utils import load_raw_data, save_dataframe, save_dict_as_csv

log = setup_logger()

def print_summary(df, bundle, scorecard, status, output_dir):
    """Prints a readable console summary of the Phase 8 run."""
    critical = int(
        (scorecard["severity"].eq("CRITICAL") & scorecard["violations"].gt(0)).sum()
    )
    high = int((scorecard["severity"].eq("HIGH") & scorecard["violations"].gt(0)).sum())
    medium = int((scorecard["severity"].eq("MEDIUM") & scorecard["violations"].gt(0)).sum())

    print("\n" + "=" * 72)
    print("PHASE 8 SUMMARY - DATA PROFILING & DATA QUALITY ASSESSMENT")
    print("=" * 72)
    print(f"Dataset shape           : {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Duplicate key rows      : {bundle['duplicates']['duplicate_key_rows']}")
    print(f"DQ rules evaluated      : {len(scorecard)}")
    print(f"  CRITICAL breaches     : {critical}")
    print(f"  HIGH breaches         : {high}")
    print(f"  MEDIUM breaches       : {medium}")
    print(f"Overall DQ gate status  : {status}")
    print(f"Artefacts written to    : {output_dir}/")
    print("=" * 72)

    top_issues = (
        scorecard[scorecard["violations"] > 0]
        .sort_values("violations", ascending=False)
        .head(5)
    )
    if not top_issues.empty:
        print("\nTOP 5 ISSUES BY VOLUME")
        print("-" * 72)
        print(top_issues.to_string(index=False))
        print()

def run_phase08():
    """Executes the full Phase 8 pipeline and returns its results."""
    log.info("Starting Phase 8: Data Profiling & Data Quality Assessment")

    # Config and raw data
    cfg = load_config()
    raw_path = cfg["data"]["raw_path"]
    primary_key = cfg["data"]["primary_key"]
    output_dir = cfg["reports"]["phase08_directory"]

    # ---- Load ----
    df = load_raw_data(raw_path)

    # ---- Step 2: Profiling ----
    profiler = DataProfiler(df, primary_key)
    bundle = profiler.run_full_profile()

    save_dataframe(bundle["structural"], output_dir, "structural_profile.csv")
    save_dataframe(bundle["statistical"], output_dir, "statistical_profile.csv")
    save_dataframe(bundle["categorical"], output_dir, "categorical_profile.csv")
    save_dataframe(bundle["duplicates"], output_dir, "duplicates_profile.csv")

    # ---- Step 3: Data Quality Assessment ----
    dq_checker = DataQualityChecker(df, dq_config = cfg['data_quality'])
    scorecard = dq_checker.run_full_dq_assessment()
    status = dq_checker.overall_dq_status(scorecard)

    save_dataframe(scorecard, output_dir, "dq_scorecard.csv")
    save_dict_as_csv(
        {
            "phase": "Phase 8",
            "rows": df.shape[0],
            "columns": df.shape[1],
            "rules_evaluated": len(scorecard),
            "critical_breaches": int(
                (scorecard["severity"].eq("CRITICAL") & scorecard["violations"].gt(0)).sum()
            ),
            "dq_gate_status": status,
        },
        output_dir,
        "dq_gate_summary.csv",
    )
    # ---- Summary ----
    print_summary(df, bundle, scorecard, status, output_dir)

    log.info("########## PHASE 8: DATA PROFILING & DQ ASSESSMENT - END ##########")
    return {"profile": bundle, "scorecard": scorecard, "status": status}

if __name__ == "__main__":
    results = run_phase08()
    # Exit code 1 if the DQ gate failed, so CI/automation can catch it.
    sys.exit(0 if results["status"] == "PASS" else 1)