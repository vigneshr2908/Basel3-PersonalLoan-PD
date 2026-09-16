"""
src/eda/eda_visualizer.py

Phase 9d - Key visualisations from the 9a-9c findings.

Author: Vignesh R
Project: Basel III PD Modelling
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.ingestion.logger import setup_logger
from src.utils.plot_utils import save_figure

log = setup_logger()

# Colour convention held constant across every chart in this file, so a
# reader learns it once: red = risk/weak, green = safe/strong.
_IV_COLORS = {
    "STRONG": "#2E7D32", "SUSPICIOUSLY_STRONG": "#2E7D32",
    "MEDIUM": "#F9A825", "WEAK": "#EF6C00", "UNPREDICTIVE": "#C62828",
}


class EDAVisualizer:
    """Builds the Phase 9 chart set from 9a/9b/9c outputs already in memory."""

    def __init__(self, output_dir: str, viz_config: dict):
        self.output_dir = f"{output_dir}/plots"
        self.dpi = viz_config["figure_dpi"]
        self.top_n = viz_config["top_n_predictors"]
        log.info("EDAVisualizer initialised | output=%s", self.output_dir)

    def plot_iv_ranking(self, variable_summary: pd.DataFrame) -> str:
        """Horizontal bar of every variable's IV, coloured by strength class."""
        data = variable_summary.sort_values("iv", ascending=True)
        colors = data["iv_class"].map(_IV_COLORS).fillna("#9E9E9E")

        fig, ax = plt.subplots(figsize=(9, 8))
        ax.barh(data["variable"], data["iv"], color=colors)
        ax.set_xlabel("Information Value (IV)")
        ax.set_title("Predictive Strength by Variable (Phase 9b)")
        ax.axvline(0.02, color="grey", linestyle="--", linewidth=0.8)
        ax.axvline(0.30, color="grey", linestyle="--", linewidth=0.8)

        path = save_figure(fig, self.output_dir, "iv_ranking.png", self.dpi)
        return str(path)

    def plot_woe_profiles(self, bin_detail: pd.DataFrame,
                          variable_summary: pd.DataFrame) -> str:
        """
        WOE by bin for the top-N predictors, as small multiples.

        A monotonic staircase confirms the variable behaves as a clean
        scorecard predictor; a jagged line flags a variable needing
        different binning in Phase 12.
        """
        top_vars = variable_summary.head(self.top_n)["variable"].tolist()

        fig, axes = plt.subplots(1, len(top_vars), figsize=(5 * len(top_vars), 4),
                                 sharey=True)
        if len(top_vars) == 1:
            axes = [axes]

        for ax, var in zip(axes, top_vars):
            subset = bin_detail[bin_detail["variable"] == var]
            ax.plot(range(len(subset)), subset["woe"], marker="o", color="#1565C0")
            ax.axhline(0, color="grey", linewidth=0.8)
            ax.set_title(var)
            ax.set_xlabel("Bin (ordered)")
            ax.set_xticks(range(len(subset)))
            ax.set_xticklabels(range(1, len(subset) + 1))

        axes[0].set_ylabel("Weight of Evidence")
        fig.suptitle("WOE Profile - Top Predictors (Phase 9b)")

        path = save_figure(fig, self.output_dir, "woe_profiles_top.png", self.dpi)
        return str(path)

    def plot_correlation_heatmap(self, matrix: pd.DataFrame) -> str:
        """Correlation heatmap for numeric features (Phase 9c)."""
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(matrix.values, cmap="RdBu_r", vmin=-1, vmax=1)

        ax.set_xticks(range(len(matrix.columns)))
        ax.set_xticklabels(matrix.columns, rotation=90)
        ax.set_yticks(range(len(matrix.index)))
        ax.set_yticklabels(matrix.index)
        ax.set_title("Spearman Correlation Matrix (Phase 9c)")
        fig.colorbar(im, ax=ax, shrink=0.8)

        path = save_figure(fig, self.output_dir, "correlation_heatmap.png", self.dpi)
        return str(path)

    def generate_all(self, variable_summary, bin_detail, correlation_matrix) -> dict:
        """Runs every chart and returns their file paths."""
        log.info("=== Generating Phase 9 chart set ===")
        paths = {
            "iv_ranking": self.plot_iv_ranking(variable_summary),
            "woe_profiles": self.plot_woe_profiles(bin_detail, variable_summary),
            "correlation_heatmap": self.plot_correlation_heatmap(correlation_matrix),
        }
        log.info("=== Chart set complete | %d charts ===", len(paths))
        return paths