"""Step 4: PCA, factor analysis and canonical correlation (H1).

Purpose
    H1: a few principal components explain most of the variation in the 49 industry
    returns, and PC1 acts like a market factor. We run PCA on the covariance matrix
    (main) and the correlation matrix (check), measure uncertainty with a moving-block
    bootstrap, check stability across the two halves of the sample, fit a maximum
    likelihood factor model (Sigma = LL' + Psi), and link the PCs to the five
    Fama-French factors with canonical correlation.

Inputs
    data/processed/monthly_panel.csv

Outputs
    figures/h1_*.png                     6 figures
    results/pca_loadings_cov.csv         eigenvectors, covariance PCA (first 10 PCs)
    results/pca_loadings_corr.csv        eigenvectors, correlation PCA (first 10 PCs)
    results/pc_scores.csv                scores on the first 10 covariance PCs
    results/h1_variance_explained.csv    eigenvalues and variance shares, both PCAs
    results/h1_fa_choice.csv             fit of the 3, 4 and 5 factor models
    results/h1_fa_loadings.csv           varimax loadings, communalities, Psi
    results/h1_cancorr.csv               canonical correlations and Bartlett's tests
    results/h1_key_numbers.csv / .md     key numbers

Run
    python 04_pca_fa.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.multivariate.cancorr import CanCorr

import utils
from utils import BLUE, DIVERGING, ORANGE, label_axes, save_figure

N_SHOW = 10                  # PCs shown in the scree plot and tables
N_BOOTSTRAP = 1000           # moving-block bootstrap replications
BLOCK_LENGTH = 12            # months per block, keeps one year of dependence together
FA_CANDIDATES = [3, 4, 5]    # numbers of factors tried in factor analysis
LOADING_CUTOFF = 0.4         # a factor needs at least one loading this large to count


# ---- PCA -------------------------------------------------------------------
def run_pca(Y, use_corr=False):
    """PCA of the covariance (default) or correlation matrix of Y.

    Returns eigenvalues, eigenvectors (49 x 49, one column per PC) and the share
    of total variance for each PC.
    """
    matrix = Y.corr() if use_corr else Y.cov()
    values, vectors = utils.pca_eigen(matrix)
    return values, vectors, values / values.sum()


def pc_scores(Y, vectors, k):
    """Scores on the first k PCs: centered returns times eigenvectors."""
    centered = (Y - Y.mean()).to_numpy()
    names = [f"PC{i + 1}" for i in range(k)]
    return pd.DataFrame(centered @ vectors[:, :k], index=Y.index, columns=names)


def variance_table(values_cov, values_corr, k=N_SHOW):
    """Eigenvalues, variance shares and cumulative shares for the first k PCs."""
    table = pd.DataFrame(index=pd.Index(range(1, k + 1), name="PC"))
    for label, values in [("cov", values_cov), ("corr", values_corr)]:
        share = values / values.sum()
        table[f"eigenvalue_{label}"] = values[:k]
        table[f"share_{label}"] = share[:k]
        table[f"cumulative_{label}"] = np.cumsum(share)[:k]
    return table


def pc1_share(Y_array):
    """Share of total variance explained by PC1 of the covariance matrix."""
    values = np.linalg.eigvalsh(np.cov(Y_array, rowvar=False))
    return values[-1] / values.sum()


def block_bootstrap_indices(n, block, rng):
    """Row indices for one moving-block bootstrap sample of length n."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=n_blocks)
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def bootstrap_pc1_share(Y, n_reps=N_BOOTSTRAP, block=BLOCK_LENGTH, seed=utils.SEED):
    """PC1 variance share in each moving-block bootstrap sample."""
    rng = np.random.default_rng(seed)
    data = Y.to_numpy()
    shares = np.empty(n_reps)
    for rep in range(n_reps):
        shares[rep] = pc1_share(data[block_bootstrap_indices(len(data), block, rng)])
    return shares


def split_half_stability(Y):
    """PC1 share in each half of the sample and cosine similarity of PC1 loadings."""
    half = len(Y) // 2
    first, second = Y.iloc[:half], Y.iloc[half:]
    _, vec_first, share_first = run_pca(first)
    _, vec_second, share_second = run_pca(second)
    # Eigenvectors have unit length, so the dot product is the cosine similarity.
    cosine = abs(vec_first[:, 0] @ vec_second[:, 0])
    return {
        "first_half": f"{first.index[0]} to {first.index[-1]}",
        "second_half": f"{second.index[0]} to {second.index[-1]}",
        "pc1_share_first_half": share_first[0],
        "pc1_share_second_half": share_second[0],
        "pc1_loading_cosine_halves": cosine,
    }


# ---- Factor analysis -------------------------------------------------------
def fit_factor_analysis(Y, n_factors):
    """Maximum likelihood factor analysis with varimax rotation (on correlations)."""
    utils.patch_factor_analyzer()
    from factor_analyzer import FactorAnalyzer

    model = FactorAnalyzer(n_factors=n_factors, rotation="varimax", method="ml")
    model.fit(Y)
    return model


def factor_fit_summary(Y, model):
    """Variance explained and residual correlations of one fitted factor model."""
    L = model.loadings_                                   # 49 x m loadings
    psi = model.get_uniquenesses()                        # specific variances
    residual = Y.corr().to_numpy() - (L @ L.T + np.diag(psi))
    off = utils.off_diagonal(residual)
    return {
        "n_factors": L.shape[1],
        "cumulative_variance": model.get_factor_variance()[2][-1],
        "rmsr_offdiag": np.sqrt(np.mean(off ** 2)),
        "max_abs_residual": np.abs(off).max(),
        "smallest_max_loading": np.abs(L).max(axis=0).min(),
        "factors_with_loading_above_cutoff": int((np.abs(L).max(axis=0) >= LOADING_CUTOFF).sum()),
    }


def choose_n_factors(choice_table):
    """Largest k whose every factor has at least one loading of LOADING_CUTOFF or more.

    A factor with no sizable loading is not interpretable, so adding it does not help.
    """
    usable = choice_table[choice_table["smallest_max_loading"] >= LOADING_CUTOFF]
    return int(usable["n_factors"].max())


# ---- Canonical correlation -------------------------------------------------
def canonical_correlation(scores, X):
    """Canonical correlations between PC scores and factors, with Bartlett's tests."""
    cca = CanCorr(scores.to_numpy(), X.to_numpy())
    rho = np.asarray(cca.cancorr)
    n, p, q = len(scores), scores.shape[1], X.shape[1]
    rows = []
    for k in range(len(rho)):
        # Bartlett: H0 says canonical correlations k+1, k+2, ... are all zero
        chi2 = -(n - 1 - (p + q + 1) / 2) * np.sum(np.log(1 - rho[k:] ** 2))
        df = (p - k) * (q - k)
        rows.append({"canonical_pair": k + 1, "canonical_corr": rho[k],
                     "bartlett_chi2": chi2, "df": df,
                     "p_value": stats.chi2.sf(chi2, df)})
    return pd.DataFrame(rows).set_index("canonical_pair")


# ---- Figures ---------------------------------------------------------------
def plot_scree(table):
    """Scree plot of the first 10 PCs for covariance and correlation PCA."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(table.index, table["share_cov"] * 100, "o-", color=BLUE, lw=2,
            label="Covariance PCA (main)")
    ax.plot(table.index, table["share_corr"] * 100, "s--", color=ORANGE, lw=2,
            label="Correlation PCA (check)")
    ax.set_xticks(table.index)
    ax.legend()
    label_axes(ax, "Scree plot: variance explained by each principal component",
               "Principal component", "Share of total variance (%)")
    return save_figure(fig, "h1_scree_plot")


def plot_loadings_heatmap(loadings, names):
    """Heatmap of PC1-PC3 loadings (covariance PCA) across the 49 industries."""
    data = loadings.iloc[:, :3]
    order = data["PC1"].sort_values().index
    limit = np.abs(data.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(5.5, 11))
    image = ax.imshow(data.loc[order], cmap=DIVERGING, vmin=-limit, vmax=limit,
                      aspect="auto")
    ax.set_xticks(range(3), data.columns)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="Eigenvector loading (unitless)")
    label_axes(ax, "PC1-PC3 loadings, covariance PCA",
               "Principal component", "Industry (sorted by PC1 loading)")
    return save_figure(fig, "h1_loadings_heatmap")


def plot_loadings_scatter(loadings):
    """PC1 vs. PC2 loadings, labeled with industry names."""
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(loadings["PC1"], loadings["PC2"], color=BLUE, s=20)
    for name, row in loadings.iterrows():
        ax.annotate(name, (row["PC1"], row["PC2"]), fontsize=7,
                    xytext=(3, 2), textcoords="offset points")
    ax.axhline(0, color="#999999", lw=0.8)
    label_axes(ax, "PC1 vs. PC2 loadings by industry (covariance PCA)",
               "PC1 loading (unitless)", "PC2 loading (unitless)")
    return save_figure(fig, "h1_loadings_pc1_pc2")


def plot_pc1_vs_market(pc1, market, corr):
    """PC1 scores against Mkt-RF (both in % per month)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(market * 100, pc1 * 100, s=8, color=BLUE, alpha=0.5)
    label_axes(ax, f"PC1 score vs. market factor (r = {corr:.3f})",
               "Mkt-RF (% per month)", "PC1 score (% per month, unit-length weights)")
    return save_figure(fig, "h1_pc1_vs_market")


def plot_bootstrap(shares, estimate, ci):
    """Histogram of bootstrap PC1 variance shares with the 95% interval."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(shares * 100, bins=40, color="#9dc8f7", edgecolor="white")
    ax.axvline(estimate * 100, color=ORANGE, lw=2, label=f"Sample: {estimate:.1%}")
    for bound in ci:
        ax.axvline(bound * 100, color=BLUE, lw=1.5, ls="--")
    ax.plot([], [], color=BLUE, ls="--", label=f"95% CI: {ci[0]:.1%} to {ci[1]:.1%}")
    ax.legend()
    label_axes(ax, f"Moving-block bootstrap of the PC1 variance share "
               f"({N_BOOTSTRAP} reps, {BLOCK_LENGTH}-month blocks)",
               "PC1 share of total variance (%)", "Bootstrap samples (count)")
    return save_figure(fig, "h1_bootstrap_pc1_share")


def plot_fa_loadings(fa_table, n_factors):
    """Heatmap of varimax-rotated factor loadings."""
    names = [f"Factor{i + 1}" for i in range(n_factors)]
    data = fa_table[names]
    order = data.idxmax(axis=1).sort_values().index  # group industries by main factor
    fig, ax = plt.subplots(figsize=(6, 11))
    image = ax.imshow(data.loc[order], cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(n_factors), names)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="Loading (correlation, unitless)")
    label_axes(ax, f"ML factor analysis, {n_factors} factors, varimax",
               "Rotated factor", "Industry (grouped by largest loading)")
    return save_figure(fig, "h1_fa_loadings_heatmap")


# ---- Main ------------------------------------------------------------------
def main():
    utils.set_plot_style()
    Y, X = utils.split_panel(utils.load_panel())
    industries = list(Y.columns)
    pc_names = [f"PC{i + 1}" for i in range(N_SHOW)]

    # PCA on covariance (main) and correlation (check)
    values_cov, vectors_cov, share_cov = run_pca(Y)
    values_corr, vectors_corr, share_corr = run_pca(Y, use_corr=True)
    table = variance_table(values_cov, values_corr)
    utils.save_table(table, "h1_variance_explained")
    plot_scree(table)

    loadings_cov = pd.DataFrame(vectors_cov[:, :N_SHOW], index=industries, columns=pc_names)
    loadings_corr = pd.DataFrame(vectors_corr[:, :N_SHOW], index=industries, columns=pc_names)
    loadings_cov.index.name = loadings_corr.index.name = "industry"
    utils.save_table(loadings_cov, "pca_loadings_cov")
    utils.save_table(loadings_corr, "pca_loadings_corr")
    plot_loadings_heatmap(loadings_cov, industries)
    plot_loadings_scatter(loadings_cov)

    # PC1 as a market factor
    scores = pc_scores(Y, vectors_cov, N_SHOW)
    utils.save_table(scores, "pc_scores")
    corr_pc1_market = np.corrcoef(scores["PC1"], X["Mkt-RF"])[0, 1]
    plot_pc1_vs_market(scores["PC1"], X["Mkt-RF"], corr_pc1_market)

    # Uncertainty and stability of the PC1 share
    boot = bootstrap_pc1_share(Y)
    ci = np.percentile(boot, [2.5, 97.5])
    plot_bootstrap(boot, share_cov[0], ci)
    halves = split_half_stability(Y)

    # Factor analysis: try 3 to 5 factors, keep the largest interpretable model
    fits = {k: fit_factor_analysis(Y, k) for k in FA_CANDIDATES}
    choice = pd.DataFrame([factor_fit_summary(Y, fits[k]) for k in FA_CANDIDATES])
    utils.save_table(choice, "h1_fa_choice", index=False)
    n_factors = choose_n_factors(choice)
    model = fits[n_factors]
    fa_names = [f"Factor{i + 1}" for i in range(n_factors)]
    fa_table = pd.DataFrame(model.loadings_, index=industries, columns=fa_names)
    fa_table["communality"] = model.get_communalities()
    fa_table["specific_variance_psi"] = model.get_uniquenesses()
    fa_table.index.name = "industry"
    utils.save_table(fa_table, "h1_fa_loadings")
    plot_fa_loadings(fa_table, n_factors)

    # Canonical correlation: first 5 PC scores vs. the five factors
    cancorr = canonical_correlation(scores.iloc[:, :5], X)
    utils.save_table(cancorr, "h1_cancorr")

    chosen = choice.set_index("n_factors").loc[n_factors]
    numbers = {
        "pc1_share_cov": share_cov[0],
        "pc2_share_cov": share_cov[1],
        "pc3_share_cov": share_cov[2],
        "cum_share_3_cov": table.loc[3, "cumulative_cov"],
        "cum_share_5_cov": table.loc[5, "cumulative_cov"],
        "cum_share_10_cov": table.loc[10, "cumulative_cov"],
        "pc1_share_corr": share_corr[0],
        "cum_share_3_corr": table.loc[3, "cumulative_corr"],
        "cum_share_5_corr": table.loc[5, "cumulative_corr"],
        "corr_eigenvalues_above_1": int((values_corr > 1).sum()),
        "pc1_loadings_all_positive": bool((vectors_cov[:, 0] > 0).all()),
        "pc1_loading_min": vectors_cov[:, 0].min(),
        "pc1_loading_max": vectors_cov[:, 0].max(),
        "pc1_top_loading_industry": loadings_cov["PC1"].idxmax(),
        "pc1_bottom_loading_industry": loadings_cov["PC1"].idxmin(),
        "corr_pc1_score_market": corr_pc1_market,
        "bootstrap_pc1_share_ci_low": ci[0],
        "bootstrap_pc1_share_ci_high": ci[1],
        "bootstrap_reps": N_BOOTSTRAP,
        "bootstrap_block_length": BLOCK_LENGTH,
        **halves,
        "fa_n_factors_chosen": n_factors,
        "fa_cumulative_variance": chosen["cumulative_variance"],
        "fa_rmsr_offdiag": chosen["rmsr_offdiag"],
        "fa_median_communality": fa_table["communality"].median(),
        "fa_lowest_communality_industry": fa_table["communality"].idxmin(),
        "fa_lowest_communality": fa_table["communality"].min(),
        "fa_highest_communality_industry": fa_table["communality"].idxmax(),
        "fa_highest_communality": fa_table["communality"].max(),
        **{f"cancorr_{i}": cancorr.loc[i, "canonical_corr"] for i in cancorr.index},
        **{f"bartlett_p_{i}": cancorr.loc[i, "p_value"] for i in cancorr.index},
    }
    notes = [
        "Shares are of total variance (trace of the covariance or correlation matrix).",
        "Eigenvector signs are fixed so each PC has a positive mean loading.",
        f"Number of factors: largest k in {FA_CANDIDATES} whose every rotated factor has "
        f"a loading of at least {LOADING_CUTOFF}; see h1_fa_choice.csv.",
        "Bartlett test k: H0 says canonical correlations k, k+1, ..., 5 are all zero.",
    ]
    utils.save_key_numbers(numbers, "h1_key_numbers", "H1 key numbers (PCA and FA)", notes)
    print(choice.round(4).to_string(index=False))
    print(cancorr.round(4).to_string())
    print(pd.Series(numbers).to_string())
    return numbers


if __name__ == "__main__":
    main()
