"""Step 6: Clustering industries by their PCA loadings (H3).

Purpose
    H3: industries with similar PCA loadings form clusters, and the clusters have
    similar factor exposures. We cluster the 49 industries (Ward linkage) on their
    loadings on the first k PCs of the CORRELATION matrix, so that volatile
    industries do not dominate. k is the number of factors chosen in H1. We then
    check the clusters with a second method (1 - correlation, average linkage) and
    compare the clusters' five-factor betas.

Inputs
    data/processed/monthly_panel.csv
    results/h1_key_numbers.csv     (k chosen in H1)
    results/factor_exposures.csv   (five-factor betas from 05_factor_models.py)

Outputs
    figures/h3_*.png                     3 figures
    results/h3_clusters.csv              cluster membership (both methods)
    results/h3_silhouette.csv            silhouette scores for 3 to 6 clusters
    results/h3_beta_tests.csv            tests of betas across clusters
    results/h3_cluster_betas.csv         mean beta by cluster
    results/h3_key_numbers.csv / .md     key numbers

Run
    python 06_clustering.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score
from statsmodels.multivariate.manova import MANOVA

import utils
from utils import BLUE, CATEGORICAL, ORANGE, label_axes, save_figure

CLUSTER_RANGE = range(3, 7)    # numbers of clusters considered
MIN_CLUSTER_FOR_MANOVA = 6     # smaller clusters make MANOVA unreliable


# ---- Clustering ------------------------------------------------------------
def scaled_loadings(Y, k):
    """Loadings on the first k correlation-matrix PCs, scaled by sqrt(eigenvalue).

    Scaled loadings are the correlations between each industry and each PC, so a
    PC that explains more variance also counts more in the distance.
    """
    values, vectors = utils.pca_eigen(Y.corr())
    names = [f"PC{i + 1}" for i in range(k)]
    return pd.DataFrame(vectors[:, :k] * np.sqrt(values[:k]), index=Y.columns, columns=names)


def ward_tree(loadings):
    """Ward linkage on Euclidean distances between loading vectors."""
    return linkage(loadings.to_numpy(), method="ward")


def correlation_tree(Y):
    """Average linkage on the distance 1 - correlation (the check method)."""
    distance = 1 - Y.corr().to_numpy()
    np.fill_diagonal(distance, 0)
    return linkage(squareform(distance, checks=False), method="average")


def silhouette_table(loadings, tree):
    """Silhouette score and cluster sizes for each number of clusters."""
    rows = []
    for n_clusters in CLUSTER_RANGE:
        labels = fcluster(tree, n_clusters, criterion="maxclust")
        rows.append({"n_clusters": n_clusters,
                     "silhouette": silhouette_score(loadings, labels),
                     "sizes": "/".join(str(s) for s in np.bincount(labels)[1:])})
    return pd.DataFrame(rows)


def largest_height_gap(tree):
    """Number of clusters (in CLUSTER_RANGE) just below the largest jump in merge height."""
    heights = tree[:, 2]
    n = len(heights) + 1
    # Cutting into c clusters sits between merge heights[n - c - 1] and heights[n - c].
    gaps = {c: heights[n - c] - heights[n - c - 1] for c in CLUSTER_RANGE}
    return max(gaps, key=gaps.get), gaps


# ---- Comparing betas across clusters ---------------------------------------
def compare_betas(betas, labels):
    """MANOVA (Pillai) if every cluster is big enough, else per-beta ANOVA and Kruskal-Wallis."""
    sizes = labels.value_counts()
    rows = []
    if sizes.min() >= MIN_CLUSTER_FOR_MANOVA:
        data = betas.rename(columns=lambda c: c.replace("-", "_")).assign(cluster=labels.astype(str))
        formula = " + ".join(data.columns[:-1]) + " ~ cluster"
        result = MANOVA.from_formula(formula, data=data).mv_test()
        pillai = result.results["cluster"]["stat"].loc["Pillai's trace"]
        rows.append({"test": "MANOVA, Pillai's trace", "beta": "all five",
                     "statistic": pillai["Value"], "p_value": pillai["Pr > F"]})
        return pd.DataFrame(rows), "MANOVA"
    for factor in betas.columns:
        groups = [betas.loc[labels == c, factor] for c in sorted(labels.unique())]
        anova = stats.f_oneway(*groups)
        kruskal = stats.kruskal(*groups)
        rows.append({"test": "one-way ANOVA (F)", "beta": factor,
                     "statistic": anova.statistic, "p_value": anova.pvalue})
        rows.append({"test": "Kruskal-Wallis (H)", "beta": factor,
                     "statistic": kruskal.statistic, "p_value": kruskal.pvalue})
    return pd.DataFrame(rows), "per-beta ANOVA and Kruskal-Wallis"


# ---- Figures ---------------------------------------------------------------
def plot_dendrogram(tree, names, n_clusters):
    """Ward dendrogram with industry names and the chosen cut."""
    heights = tree[:, 2]
    cut = (heights[-n_clusters] + heights[-n_clusters + 1]) / 2
    # Same colors as the beta boxplots; scipy colors clusters left to right,
    # which matches the fcluster numbering here (checked against h3_clusters.csv).
    set_link_color_palette(CATEGORICAL[:n_clusters])
    fig, ax = plt.subplots(figsize=(13, 5))
    dendrogram(tree, labels=list(names), color_threshold=cut, leaf_font_size=8, ax=ax,
               above_threshold_color="#999999")
    ax.axhline(cut, color="#191919", ls="--", lw=1.2, label=f"Cut into {n_clusters} clusters")
    ax.legend()
    ax.grid(axis="x", visible=False)
    label_axes(ax, "Ward clustering of industries on correlation-PCA loadings",
               "Industry", "Merge height (Ward distance, unitless)")
    return save_figure(fig, "h3_dendrogram")


def plot_silhouette(table, chosen):
    """Silhouette score for each number of clusters."""
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [ORANGE if c == chosen else BLUE for c in table["n_clusters"]]
    ax.bar(table["n_clusters"], table["silhouette"], color=colors, width=0.6)
    for _, row in table.iterrows():
        ax.text(row["n_clusters"], row["silhouette"], f"{row['silhouette']:.3f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_xticks(table["n_clusters"])
    ax.grid(axis="x", visible=False)
    label_axes(ax, "Silhouette score by number of clusters (Ward)",
               "Number of clusters", "Average silhouette score (unitless)")
    return save_figure(fig, "h3_silhouette")


def plot_betas_by_cluster(betas, labels):
    """Boxplots of each five-factor beta by cluster."""
    clusters = sorted(labels.unique())
    fig, axes = plt.subplots(1, len(betas.columns), figsize=(16, 4.2))
    for ax, factor in zip(axes, betas.columns):
        data = [betas.loc[labels == c, factor] for c in clusters]
        parts = ax.boxplot(data, tick_labels=[f"C{c}" for c in clusters], widths=0.6,
                           patch_artist=True, showfliers=False,
                           medianprops={"color": "#191919"})
        for patch, color in zip(parts["boxes"], CATEGORICAL):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        for i, values in enumerate(data, start=1):
            ax.scatter(np.full(len(values), i), values, s=10, color="#191919", zorder=3)
        ax.grid(axis="x", visible=False)
        label_axes(ax, factor, "Cluster", "Beta (unitless)" if factor == betas.columns[0] else "")
    fig.suptitle("Five-factor betas by cluster (descriptive: betas are estimates)",
                 fontweight="bold")
    return save_figure(fig, "h3_betas_by_cluster")


# ---- Main ------------------------------------------------------------------
def main():
    utils.set_plot_style()
    Y, _ = utils.split_panel(utils.load_panel())
    k = int(utils.load_key_numbers("h1_key_numbers")["fa_n_factors_chosen"])

    # Ward clustering on scaled correlation-PCA loadings
    loadings = scaled_loadings(Y, k)
    tree = ward_tree(loadings)
    silhouettes = silhouette_table(loadings, tree)
    utils.save_table(silhouettes, "h3_silhouette", index=False)
    n_clusters = int(silhouettes.loc[silhouettes["silhouette"].idxmax(), "n_clusters"])
    gap_choice, _ = largest_height_gap(tree)
    labels = pd.Series(fcluster(tree, n_clusters, criterion="maxclust"),
                       index=Y.columns, name="cluster_ward")
    plot_dendrogram(tree, Y.columns, n_clusters)
    plot_silhouette(silhouettes, n_clusters)

    # Check: 1 - correlation with average linkage, same number of clusters
    check_labels = pd.Series(fcluster(correlation_tree(Y), n_clusters, criterion="maxclust"),
                             index=Y.columns, name="cluster_corr_average")
    ari = adjusted_rand_score(labels, check_labels)
    membership = pd.concat([labels, check_labels, loadings], axis=1)
    membership.index.name = "industry"
    utils.save_table(membership.sort_values(["cluster_ward", "PC1"]), "h3_clusters")

    # Do clusters differ in their five-factor betas?
    exposures = pd.read_csv(utils.RESULTS_DIR / "factor_exposures.csv", index_col="industry")
    betas = exposures.loc[Y.columns, utils.FACTORS]
    tests, test_used = compare_betas(betas, labels)
    utils.save_table(tests, "h3_beta_tests", index=False)
    cluster_betas = betas.groupby(labels).mean()
    cluster_betas.insert(0, "size", labels.value_counts().sort_index())
    utils.save_table(cluster_betas, "h3_cluster_betas")
    plot_betas_by_cluster(betas, labels)

    numbers = {
        "k_pcs_used": k,
        "n_clusters": n_clusters,
        "n_clusters_largest_height_gap": gap_choice,
        "best_silhouette": silhouettes["silhouette"].max(),
        **{f"silhouette_{row.n_clusters}": row.silhouette for row in silhouettes.itertuples()},
        "cluster_sizes": "/".join(str(s) for s in labels.value_counts().sort_index()),
        "check_cluster_sizes": "/".join(str(s) for s in check_labels.value_counts().sort_index()),
        "adjusted_rand_index": ari,
        "beta_test_used": test_used,
    }
    for c in sorted(labels.unique()):
        numbers[f"cluster_{c}_members"] = ", ".join(labels.index[labels == c])
    short_test_names = {"one-way ANOVA (F)": "anova", "Kruskal-Wallis (H)": "kruskal",
                        "MANOVA, Pillai's trace": "manova_pillai"}
    for row in tests.itertuples():
        numbers[f"{short_test_names[row.test]}_p_{row.beta}"] = row.p_value
    notes = [
        f"Clustering uses the first {k} PCs of the correlation matrix (the k chosen in H1).",
        "Number of clusters: highest average silhouette score among 3 to 6.",
        f"Smallest cluster has {labels.value_counts().min()} industries; MANOVA needs at least "
        f"{MIN_CLUSTER_FOR_MANOVA} per cluster, so the test used is: {test_used}.",
        "Betas are estimates, so the beta comparison is descriptive.",
    ]
    utils.save_key_numbers(numbers, "h3_key_numbers", "H3 key numbers (clustering)", notes)
    print(silhouettes.to_string(index=False))
    print(cluster_betas.round(3).to_string())
    print(tests.to_string(index=False))
    print(pd.Series(numbers).to_string())
    return numbers


if __name__ == "__main__":
    main()
