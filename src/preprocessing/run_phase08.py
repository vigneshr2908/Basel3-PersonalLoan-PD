"""
src/preprocessing/run_phase08.py

Phase 8 runner: Data Profiling & Data Quality Assessment.

Coordinates the two Phase 8 modules (DataProfiler, DataQualityChecker),
persists every artefact to the Phase 8 output directory, and returns the
DQ gate status so main.py can decide whether the pipeline may continue.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import pandas as pd

from src.ingestion.logger import setup_logger
from src.ingestion.data_loader import load_dataset
from src.preprocessing.data_profiler import DataProfiler
from src.preprocessing.data_quality import DataQualityChecker
from src.utils.io_utils import save_dataframe, save_dict_as_csv

log = setup_logger()


def run_phase08(cfg: dict, df: pd.DataFrame = None) -> dict:
    """
    Execute Phase 8 end to end.

    Parameters
    ----------
    cfg : dict
        Project configuration loaded from config/config.yaml.
    df : pd.DataFrame, optional
        Pre-loaded dataset. If None, loads from cfg['dataset']['raw_path'].

    Returns
    -------
    dict
        {'profile': bundle, 'scorecard': DataFrame, 'status': 'PASS'|'FAIL'}
    """
    log.info("########## PHASE 8: DATA PROFILING & DQ ASSESSMENT - START ##########")

    if df is None:
        df = load_raw_data(cfg)

    primary_key = cfg["data"]["primary_key"]
    output_dir = cfg["reports"]["phase08_directory"]

    # ---- Profiling ----
    profiler = DataProfiler(df, primary_key=primary_key)
    bundle = profiler.run_full_profile()

    save_dataframe(bundle["structural"], output_dir, "structural_profile.csv")
    save_dataframe(bundle["statistical"], output_dir, "statistical_profile.csv")
    save_dataframe(bundle["categorical"], output_dir, "categorical_profile.csv")
    save_dict_as_csv(bundle["duplicates"], output_dir, "duplicate_report.csv")

    # ---- Data Quality ----
    dq_checker = DataQualityChecker(df, dq_config=cfg["data_quality"])
    scorecard = dq_checker.run_full_dq_assessment(primary_key=primary_key)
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

    _print_summary_08(df, bundle, scorecard, status, output_dir)

    log.info("########## PHASE 8: DATA PROFILING & DQ ASSESSMENT - END ##########")
    return {"profile": bundle, "scorecard": scorecard, "status": status}


def _print_summary_08(df, bundle, scorecard, status, output_dir):
    """Console summary of the Phase 8 run."""
    critical = int((scorecard["severity"].eq("CRITICAL") & scorecard["violations"].gt(0)).sum())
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