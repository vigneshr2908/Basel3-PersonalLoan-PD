"""
src/eda/eda_report.py

Phase 9d - Consolidated EDA report.

Pulls together the outputs of 9a, 9b, 9c, and the charts from 9d into
one markdown document, closing out Phase 9 with a single reviewable
artefact rather than nine scattered CSVs.

Author: Vignesh R
Project: Basel III PD Modelling
"""

from pathlib import Path

from src.ingestion.logger import setup_logger

log = setup_logger()


def generate_eda_report(target_summary: dict,
                        numeric_diag, categorical_diag,
                        variable_summary, pairs, vif,
                        chart_paths: dict,
                        output_path: str) -> Path:
    """
    Build the Phase 9 markdown report from results already computed in
    9a-9d. Takes no dependency on file paths for its inputs - everything
    arrives as already-loaded DataFrames/dicts, so this function has no
    disk-read failure modes of its own.
    """
    log.info("Generating consolidated Phase 9 EDA report...")

    strong = variable_summary[variable_summary["iv_class"].isin(
        ["STRONG", "SUSPICIOUSLY_STRONG"])]
    unpredictive = variable_summary[variable_summary["iv_class"] == "UNPREDICTIVE"]
    flagged_numeric = numeric_diag[numeric_diag["recommendation"] != "USE_AS_IS"]
    flagged_categorical = categorical_diag[categorical_diag["recommendation"] != "USE_AS_IS"]

    lines = []
    lines.append("# Phase 9 — Exploratory Data Analysis: Consolidated Report\n")
    lines.append(f"**Portfolio:** Retail Personal / Term Loan  ")
    lines.append(f"**Records analysed:** {target_summary['total_records']:,}\n")

    lines.append("## 9a — Target & Univariate Summary\n")
    lines.append(f"- Observed default rate: **{target_summary['event_rate_pct']}%** "
                f"({target_summary['defaults']:,} of {target_summary['total_records']:,})")
    lines.append(f"- Class balance: {target_summary['balance_assessment']} "
                f"({target_summary['imbalance_ratio']}:1)")
    lines.append(f"- Variables flagged for treatment: "
                f"{len(flagged_numeric) + len(flagged_categorical)} of "
                f"{len(numeric_diag) + len(categorical_diag)}\n")

    lines.append("## 9b — Bivariate Analysis (Information Value)\n")
    lines.append(f"![IV Ranking]({chart_paths['iv_ranking']})\n")
    lines.append(f"![WOE Profiles]({chart_paths['woe_profiles']})\n")
    lines.append("**Strong predictors (IV ≥ 0.30):**\n")
    lines.append("| Variable | IV | Monotonicity |")
    lines.append("|---|---|---|")
    for _, row in strong.iterrows():
        lines.append(f"| {row['variable']} | {row['iv']:.4f} | {row['monotonicity']} |")
    lines.append("")
    lines.append(f"**Unpredictive (IV < 0.02, drop candidates):** "
                f"{', '.join(unpredictive['variable'].tolist()) or 'none'}\n")

    lines.append("## 9c — Correlation & Multicollinearity\n")
    lines.append(f"![Correlation Heatmap]({chart_paths['correlation_heatmap']})\n")
    if not pairs.empty:
        lines.append("**Redundant pairs (resolve in Phase 12):**\n")
        lines.append("| Var 1 | Var 2 | Correlation | Keep | Drop |")
        lines.append("|---|---|---|---|---|")
        for _, row in pairs.iterrows():
            lines.append(f"| {row['variable_1']} | {row['variable_2']} | "
                        f"{row['correlation']:.3f} | {row['recommend_keep']} | "
                        f"{row['recommend_drop']} |")
    else:
        lines.append("No variable pairs exceeded the correlation threshold.")
    max_vif = vif["vif"].max()
    lines.append(f"\nMax VIF observed: {max_vif:.2f} (threshold 5.0) — "
                f"{'no multicollinearity concern' if max_vif < 5 else 'REVIEW REQUIRED'}\n")

    lines.append("## Carry-Forward Items for Phase 11/12\n")
    lines.append("1. Drop `loan_amount`, `annual_income` — UNPREDICTIVE (IV < 0.02)")
    lines.append("2. Keep `derogatory_public_records` despite low variance — "
                "32.6% vs 16.2% default rate in non-zero group")
    lines.append("3. Resolve `credit_score` vs `interest_rate` redundancy — keep `credit_score`")
    lines.append("4. Regroup thin bins in `inquiries_6m`, `delinq_2yrs` before WOE binning")
    lines.append("5. Verify `grade` is not derived from information the model already uses "
                "(potential leakage)")
    lines.append("6. Group `region` (28 categories, all individually rare)")

    report_text = "\n".join(lines)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report_text, encoding="utf-8")

    log.info("Phase 9 EDA report written to %s", out_path)
    return out_path