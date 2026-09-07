"""
src/eda/run_phase09.py

Phase 9 runner: Exploratory Data Analysis.
Currently implements sub-phase 9a (target & univariate analysis).

Author: Vignesh R
Project: Basel III PD Modelling
"""

import pandas as pd
from src.ingestion.logger import setup_logger
from src.ingestion.data_loader import load_dataset
from src.eda.target_analysis import TargetAnalyzer
from src.eda.univariate_analysis import UnivariateAnalyzer
from src.utils.io_utils import save_dataframe, save_dict_as_csv, load_raw_data
from src.eda.bivariate_analysis import BivariateAnalyzer

log = setup_logger()

def _print_summary_9a(summary, numeric_diag, categorical_diag, output_dir):
    """Console summary of sub-phase 9a."""
    all_diagnostics = pd.concat([
        numeric_diag[["variable", "recommendation"]],
        categorical_diag[["variable", "recommendation"]],
    ])
    action_needed = all_diagnostics[all_diagnostics["recommendation"] != "USE_AS_IS"]

    print("\n" + "=" * 72)
    print("PHASE 9a SUMMARY - TARGET & UNIVARIATE ANALYSIS")
    print("=" * 72)
    print(f"Total records           : {summary['total_records']:,}")
    print(f"Defaults                : {summary['defaults']:,}")
    print(f"Observed default rate   : {summary['event_rate_pct']}%")
    print(f"Imbalance ratio         : {summary['imbalance_ratio']}:1 (non-default:default)")
    print(f"Balance assessment      : {summary['balance_assessment']}")
    print("-" * 72)
    print(f"Variables analysed      : {len(all_diagnostics)}")
    print(f"Ready to use as-is      : {len(all_diagnostics) - len(action_needed)}")
    print(f"Needing treatment       : {len(action_needed)}")
    print(f"Artefacts written to    : {output_dir}/")
    print("=" * 72)

    if not action_needed.empty:
        print("\nVARIABLES FLAGGED FOR TREATMENT")
        print("-" * 72)
        print(action_needed.to_string(index=False))
        print()

def run_phase09a(cfg: dict, df: pd.DataFrame = None) -> dict:
    """Execute sub-phase 9a: target analysis and univariate diagnostics."""
    log.info("########## PHASE 9a: TARGET & UNIVARIATE ANALYSIS - START ##########")

    if df is None:
        df = load_dataset(cfg)

    target = cfg["data"]["target"]
    primary_key = cfg["data"]["primary_key"]
    output_dir = cfg["reports"]["phase09_directory"]

    # Target Analysis
    target_analyzer = TargetAnalyzer(df, target= target)
    summary = target_analyzer.target_summary()

    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.to_list()
    segment_rates = target_analyzer.event_rate_by_segment(categorical_cols)

    save_dict_as_csv(summary, output_dir, "target_summary.csv")
    save_dataframe(segment_rates, output_dir, "event_rate_by_segment.csv")

    # ---- Univariate diagnostics ----
    # The primary key and target are excluded: loan_id is an identifier with
    # no predictive meaning, and the target must not be analysed as a feature.
    univariate = UnivariateAnalyzer(
        df, eda_config=cfg["eda"], exclude_cols=[primary_key, target]
    )
    numeric_diagnostics = univariate.analyse_numeric()
    categorical_diagnostics = univariate.analyse_categorical()

    save_dataframe(numeric_diagnostics, output_dir, "univariate_numeric.csv")
    save_dataframe(categorical_diagnostics, output_dir, "univariate_categorical.csv")

    _print_summary_9a(summary, numeric_diagnostics, categorical_diagnostics, output_dir)

    log.info("########## PHASE 9a: TARGET & UNIVARIATE ANALYSIS - END ##########")
    return {
        "target_summary": summary,
        "segment_rates": segment_rates,
        "numeric_diagnostics": numeric_diagnostics,
        "categorical_diagnostics": categorical_diagnostics,
    }

def _print_summary_9b(variable_summary, output_dir):
    """Console summary of sub-phase 9b."""
    strong = variable_summary[variable_summary["iv_class"].isin(
        ["STRONG", "SUSPICIOUSLY_STRONG"])]
    unpredictive = variable_summary[variable_summary["iv_class"] == "UNPREDICTIVE"]

    # A bin holding under 1% of the portfolio produces unstable WOE and
    # must be regrouped before Phase 12.
    thin_bins = variable_summary[variable_summary["min_bin_pct"] < 1.0]

    print("\n" + "=" * 88)
    print("PHASE 9b SUMMARY - BIVARIATE ANALYSIS")
    print("=" * 88)
    print(f"Variables analysed      : {len(variable_summary)}")
    print(f"  STRONG (IV >= 0.30)   : {len(strong)}")
    print(f"  UNPREDICTIVE (IV<0.02): {len(unpredictive)}")
    print(f"  With thin bins (<1%)  : {len(thin_bins)}")
    print(f"Artefacts written to    : {output_dir}/")
    print("=" * 88)

    print("\nTOP 8 PREDICTORS BY INFORMATION VALUE")
    print("-" * 88)
    print(variable_summary.head(8)[
        ["variable", "type", "n_bins", "iv", "iv_class",
         "monotonicity", "event_rate_spread_pp"]
    ].to_string(index=False))

    if not thin_bins.empty:
        print("\nBINNING ISSUES - regroup before Phase 12")
        print("-" * 88)
        print(thin_bins[["variable", "n_bins", "min_bin_pct", "iv"]].to_string(index=False))
    print()

def run_phase09b(cfg: dict, df: pd.DataFrame = None) -> dict:
    """Execute sub-phase 9b: bivariate analysis against the target."""
    log.info("########## PHASE 9b: BIVARIATE ANALYSIS - START ##########")
    if df is None:
        df = load_raw_data(cfg)

    target = cfg["dataset"]["target"]
    primary_key = cfg["dataset"]["primary_key"]
    output_dir = cfg["reports"]["phase09_directory"]

    # The primary key is excluded; the target is excluded inside the class,
    # since a variable cannot be analysed against itself.
    analyzer = BivariateAnalyzer(df, target=target, eda_config=cfg["eda"],
                                 exclude_cols=[primary_key])
    bin_detail, variable_summary = analyzer.analyse()

    save_dataframe(bin_detail, output_dir, "bivariate_bin_detail.csv")
    save_dataframe(variable_summary, output_dir, "bivariate_summary.csv")

    _print_summary_9b(variable_summary, output_dir)
    log.info("########## PHASE 9b: BIVARIATE ANALYSIS - END ##########")
    return {"bin_detail": bin_detail, "variable_summary": variable_summary}