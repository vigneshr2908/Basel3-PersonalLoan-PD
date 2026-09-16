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
from src.eda.correlation_analysis import CorrelationAnalyzer
from pathlib import Path
from src.eda.eda_visualizer import EDAVisualizer
from src.eda.eda_report import generate_eda_report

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

def run_phase09c(cfg: dict, df: pd.DataFrame = None,
                 variable_summary: pd.DataFrame = None) -> dict:
    """Execute sub-phase 9c: correlation and multicollinearity analysis."""
    log.info("########## PHASE 9c: CORRELATION & MULTICOLLINEARITY - START ##########")
    if df is None:
        df = load_raw_data(cfg)

    target = cfg["dataset"]["target"]
    primary_key = cfg["dataset"]["primary_key"]
    output_dir = cfg["reports"]["phase09_directory"]

    # IV values from 9b decide which variable of a redundant pair to keep.
    # If 9c is run standalone, fall back to an empty lookup.
    if variable_summary is not None:
        iv_lookup = dict(zip(variable_summary["variable"], variable_summary["iv"]))
    else:
        log.warning("No 9b summary supplied; keep/drop advice will not use IV.")
        iv_lookup = {}

    analyzer = CorrelationAnalyzer(df, eda_config=cfg["eda"],
                                   exclude_cols=[primary_key, target],
                                   iv_lookup=iv_lookup)

    matrix = analyzer.correlation_matrix()
    pairs = analyzer.high_correlation_pairs(matrix)
    vif = analyzer.vif_analysis()
    cramers = analyzer.categorical_association()

    # The matrix keeps its index (variable names), so index=False would lose them.
    matrix.reset_index().rename(columns={"index": "variable"}).to_csv(
        f"{output_dir}/correlation_matrix.csv", index=False)
    log.info("Saved artefact | %s/correlation_matrix.csv", output_dir)

    save_dataframe(pairs, output_dir, "high_correlation_pairs.csv")
    save_dataframe(vif, output_dir, "vif_analysis.csv")
    save_dataframe(cramers, output_dir, "categorical_association.csv")

    _print_summary_9c(pairs, vif, cramers, output_dir)
    log.info("########## PHASE 9c: CORRELATION & MULTICOLLINEARITY - END ##########")
    return {"matrix": matrix, "pairs": pairs, "vif": vif, "cramers": cramers}

def _print_summary_9c(pairs, vif, cramers, output_dir):
    """Console summary of sub-phase 9c."""
    flagged_vif = vif[vif["severity"] != "ACCEPTABLE"]
    flagged_cramers = cramers[cramers["assessment"] == "HIGH_ASSOCIATION"]

    print("\n" + "=" * 88)
    print("PHASE 9c SUMMARY - CORRELATION & MULTICOLLINEARITY")
    print("=" * 88)
    print(f"Numeric variables       : {len(vif)}")
    print(f"High-correlation pairs  : {len(pairs)}")
    print(f"Variables with high VIF : {len(flagged_vif)}")
    print(f"Categorical pairs flagged: {len(flagged_cramers)}")
    print(f"Artefacts written to    : {output_dir}/")
    print("=" * 88)

    if not pairs.empty:
        print("\nREDUNDANT PAIRS - resolve in Phase 12 (keep higher IV)")
        print("-" * 88)
        print(pairs.to_string(index=False))
    else:
        print("\nNo variable pairs exceed the correlation threshold.")

    print("\nTOP 5 VIF")
    print("-" * 88)
    print(vif.head(5).to_string(index=False))
    print()

def run_phase09d(cfg: dict, phase09a: dict, phase09b: dict, phase09c: dict) -> dict:
    """
    Execute sub-phase 9d: charts + consolidated report.

    Takes the in-memory results of 9a-9c rather than reloading CSVs, since
    this always runs immediately after them in the same pipeline pass.
    """
    log.info("########## PHASE 9d: VISUALISATIONS & REPORT - START ##########")
    output_dir = cfg["reports"]["phase09_directory"]

    visualizer = EDAVisualizer(output_dir, cfg["eda"]["visualization"])
    chart_paths = visualizer.generate_all(
        phase09b["variable_summary"], phase09b["bin_detail"], phase09c["matrix"]
    )

    # The report is written directly inside output_dir, so image links inside
    # it must be relative to THAT folder (e.g. "plots/iv_ranking.png"), not
    # relative to the project root where chart_paths currently point.
    report_relative_paths = {
        name: str(Path(path).relative_to(output_dir))
        for name, path in chart_paths.items()
    }

    report_path = generate_eda_report(
        target_summary=phase09a["target_summary"],
        numeric_diag=phase09a["numeric_diagnostics"],
        categorical_diag=phase09a["categorical_diagnostics"],
        variable_summary=phase09b["variable_summary"],
        pairs=phase09c["pairs"],
        vif=phase09c["vif"],
        chart_paths=report_relative_paths,
        output_path=f"{output_dir}/Phase09_EDA_Report.md",
    )

    _print_summary_9d(chart_paths, report_path)
    log.info("########## PHASE 9d: VISUALISATIONS & REPORT - END ##########")
    return {"chart_paths": chart_paths, "report_path": str(report_path)}

def _print_summary_9d(chart_paths: dict, report_path) -> None:
    """Console summary of sub-phase 9d."""
    print("\n" + "=" * 72)
    print("PHASE 9d SUMMARY - VISUALISATIONS & CONSOLIDATED REPORT")
    print("=" * 72)
    print(f"Charts generated        : {len(chart_paths)}")
    for name, path in chart_paths.items():
        print(f"  {name:22}: {path}")
    print(f"Consolidated report     : {report_path}")
    print("=" * 72)
    print("\nPHASE 9 (9a-9d) COMPLETE\n")