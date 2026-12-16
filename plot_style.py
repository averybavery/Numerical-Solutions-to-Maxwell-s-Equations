"""Shared figure styling: white backgrounds, Computer Modern text, and one fixed color per method."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIGURE_DIR = Path(__file__).parent / "figures"
DPI = 300

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#191919"
GRAY = "#666666"

INTENSITY_CMAP = LinearSegmentedColormap.from_list(
    "white_blue", ["#ffffff", "#9dc8f7", "#338ced", "#1757ac", "#06224a"]
)


def apply_style():
    """
    Set the matplotlib defaults used by every figure in the project.

    Parameters:
        None

    Returns:
        None
    """
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "cmr10",
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "lines.markersize": 7,
        "legend.frameon": False,
    })


def save_figure(fig, name):
    """
    Save a figure as a PNG in the figures folder and close it.

    Parameters:
        fig (matplotlib.figure.Figure): Figure to save.
        name (str): File name without an extension.

    Returns:
        None
    """
    FIGURE_DIR.mkdir(exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{path.name}")
