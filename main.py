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

from src.ingestion.logger import setup_logger
from src.utils.config_loader import load_config
from src.utils.io_utils import load_raw_data
from src.preprocessing.run_phase08 import run_phase08
from src.eda.run_phase09 import run_phase09a, run_phase09b, run_phase09c, run_phase09d
from src.eda.run_phase10 import run_phase10

log = setup_logger()


def main():
    log.info("=========== PIPELINE RUN START ===========")

    cfg = load_config()
    df = load_raw_data(cfg)

    phase08 = run_phase08(cfg, df)
    if phase08["status"] == "FAIL":
        log.error("Phase 8 DQ gate FAILED. Halting pipeline.")
        return 1

    # ---- Phase 9a: Target & Univariate Analysis ----
    phase09a = run_phase09a(cfg, df)

    # ---- Phase 9b: Bivariate Analysis ----
    phase09b = run_phase09b(cfg, df)

    # ---- Phase 9c: Correlation & Multicollinearity ----
    phase09c = run_phase09c(cfg, df, phase09b["variable_summary"])

    # ---- Phase 9d: Visualisations & Consolidated Report ----
    phase09d = run_phase09d(cfg, phase09a, phase09b, phase09c)

    # ---- Phase 10: Statistical Analysis ----
    phase10 = run_phase10(cfg, df, phase09b["bin_detail"])

    log.info("=========== PIPELINE RUN COMPLETE ===========")
    return 0


if __name__ == "__main__":
    sys.exit(main())