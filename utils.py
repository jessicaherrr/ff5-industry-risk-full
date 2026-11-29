"""Shared helpers for the analysis scripts (03 to 07) and the walkthrough notebook.

Purpose: file paths, constants, data loading, one plotting style for every figure,
         save helpers for tables / figures / key numbers, and the PCA routine that
         H1, H2 and H3 all use.
Inputs:  data/processed/monthly_panel.csv, data/processed/ff3_official.csv
Outputs: none (helper functions only).
"""

import sys
from pathlib import Path

import matplotlib

# Scripts run without a screen; the notebook keeps its inline backend.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

# ---- Paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
PANEL_FILE = DATA_DIR / "monthly_panel.csv"
FF3_OFFICIAL_FILE = DATA_DIR / "ff3_official.csv"

# ---- Analysis constants ----------------------------------------------------
SEED = 2026
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]
FACTORS_3 = ["Mkt-RF", "SMB", "HML"]
NON_INDUSTRY_COLUMNS = FACTORS + ["RF", "USREC"]

# ---- Colors (one palette for every figure) ---------------------------------
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
YELLOW = "#f2a600"
MAGENTA = "#ee7fac"
GREEN = "#008a17"
VIOLET = "#6a4ce2"
RED = "#ec4647"
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"
# Diverging map for correlations and loadings: blue (negative), gray (0), red (positive)
DIVERGING = LinearSegmentedColormap.from_list("diverging", [BLUE, "#efefef", RED])

SHOW_FIGURES = False  # the notebook sets this to True to show figures inline


# ---- Data ------------------------------------------------------------------
def load_panel():
    """Read the cleaned monthly panel (excess returns in decimals)."""
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"{PANEL_FILE} not found. Run 01_clean_data.py first.")
    return pd.read_csv(PANEL_FILE, index_col="date")


def split_panel(panel):
    """Return Y (687 x 49 industry excess returns) and X (687 x 5 factors)."""
    Y = panel.drop(columns=NON_INDUSTRY_COLUMNS)
    X = panel[FACTORS]
    return Y, X


def load_ff3_official():
    """Read the official 3-factor file (robustness check only)."""
    return pd.read_csv(FF3_OFFICIAL_FILE, index_col="date")


# ---- Shared math -----------------------------------------------------------
def pca_eigen(matrix):
    """Eigenvalues (largest first) and eigenvectors of a symmetric matrix.

    Each eigenvector's sign is flipped so its mean loading is positive. The sign
    of a PC is arbitrary, and this makes PC1 read as "all industries move up".
    """
    values, vectors = np.linalg.eigh(np.asarray(matrix))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    signs = np.where(vectors.mean(axis=0) < 0, -1.0, 1.0)
    return values, vectors * signs


def patch_factor_analyzer():
    """Let factor_analyzer 0.5.1 run with scikit-learn 1.8 or newer.

    factor_analyzer still calls check_array(force_all_finite=...), an argument
    scikit-learn renamed to ensure_all_finite and then removed in 1.8. We pass the
    same value under the new name. Nothing else about the fit changes.
    """
    import inspect

    import factor_analyzer.factor_analyzer as fa_module
    from sklearn.utils import check_array

    if "force_all_finite" in inspect.signature(check_array).parameters:
        return  # older scikit-learn, no patch needed

    def check_array_compat(X, force_all_finite=True, **kwargs):
        return check_array(X, ensure_all_finite=force_all_finite, **kwargs)

    fa_module.check_array = check_array_compat


def cluster_order(corr):
    """Order of variables from average-linkage clustering on 1 - correlation.

    Used to sort heatmaps so blocks of related industries sit together.
    """
    distance = 1 - np.asarray(corr)
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average")
    return list(np.asarray(corr.columns)[leaves_list(tree)])


def off_diagonal(matrix):
    """Upper-triangle (off-diagonal) elements of a square matrix as a 1-D array."""
    matrix = np.asarray(matrix)
    rows, cols = np.triu_indices_from(matrix, k=1)
    return matrix[rows, cols]


def cov_to_corr(cov):
    """Turn a covariance matrix into a correlation matrix."""
    cov = np.asarray(cov)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


# ---- Plotting --------------------------------------------------------------
def set_plot_style():
    """Apply one look to every figure: light grid, no top/right spines, neutral text."""
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT,
        "legend.frameon": False,
    })


def label_axes(ax, title, xlabel, ylabel):
    """Set the title and axis labels of one panel."""
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def save_figure(fig, name):
    """Save a figure to figures/<name>.png, then show it (notebook) or close it."""
    FIGURES_DIR.mkdir(exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    if not fig.get_constrained_layout():
        fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)
    return path


# ---- Saving tables and key numbers -----------------------------------------
def save_table(df, name, index=True):
    """Save a table to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    df.to_csv(path, index=index)
    return path


def save_key_numbers(numbers, name, title, notes=()):
    """Save key numbers as results/<name>.csv (for 07_summary.py) and a short .md."""
    RESULTS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame({"key": list(numbers), "value": list(numbers.values())})
    table.to_csv(RESULTS_DIR / f"{name}.csv", index=False)

    lines = [f"# {title}", "", "| Key | Value |", "| --- | --- |"]
    lines += [f"| {key} | {format_value(value)} |" for key, value in numbers.items()]
    if notes:
        lines += ["", "Notes:", ""] + [f"- {note}" for note in notes]
    (RESULTS_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")


def load_key_numbers(name):
    """Read a key-number table written by save_key_numbers into a dict."""
    table = pd.read_csv(RESULTS_DIR / f"{name}.csv", dtype=str)
    return {key: to_number(value) for key, value in zip(table["key"], table["value"])}


def to_number(text):
    """Turn '687' into 687, '0.55' into 0.55, 'True' into True; leave other text alone."""
    if text in ("True", "False"):
        return text == "True"
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() and "." not in text else number


def format_value(value):
    """Format a number for the markdown summaries (4 significant digits)."""
    if isinstance(value, (int, np.integer)):
        return f"{value}"
    if isinstance(value, (float, np.floating)):
        return f"{value:.4g}"
    return str(value)
