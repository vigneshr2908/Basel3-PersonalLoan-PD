"""
src/utils/plot_utils.py

Shared plotting mechanics: consistent style and consistent saving.
Chart construction (what to plot) stays in the phase modules that use it.

Author: Vignesh R
Project: Basel III PD Modelling
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # non-interactive backend: safe on servers with no display
import matplotlib.pyplot as plt

from src.ingestion.logger import setup_logger

log = setup_logger()


def save_figure(fig, output_dir: str, filename: str, dpi: int = 120) -> Path:
    """
    Save a matplotlib figure consistently across every phase that plots.

    bbox_inches='tight' trims excess whitespace; the figure is closed after
    saving to free memory, since a long-running pipeline generating many
    charts would otherwise accumulate open figures.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    log.info("Saved chart | %s", out_path)
    return out_path