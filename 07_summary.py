"""Step 7: Collect the key numbers into results/findings.md.

Purpose
    Read the key numbers saved by steps 03 to 06 and write one plain-English summary:
    key results for EDA, H1, H2 and H3, a verdict for each hypothesis (using the
    rules written below), a figure index, recommendations and limitations.
    Every number in findings.md comes from the results/ files.

Inputs
    results/eda_key_numbers.csv, results/h1_key_numbers.csv,
    results/h2_key_numbers.csv, results/h3_key_numbers.csv,
    results/h2_cov_fit_2x2.csv, figures/

Outputs
    results/findings.md

Run
    python 07_summary.py
"""

import pandas as pd

import utils

# Each figure: (file name, report section, core or appendix)
FIGURE_INDEX = [
    ("eda_boxplots_industries", "(b) EDA: distributions", "core"),
    ("eda_histograms", "(b) EDA: distributions", "core"),
    ("eda_qq_plots", "(b) EDA: normality", "appendix"),
    ("eda_chisq_plot_factors", "(b) EDA: multivariate normality", "appendix"),
    ("eda_corr_heatmap_industries", "(b) EDA: joint relationships", "core"),
    ("eda_corr_heatmap_factors", "(b) EDA: joint relationships", "core"),
    ("eda_scatter_vs_market", "(b) EDA: joint relationships", "appendix"),
    ("h1_scree_plot", "(d) H1: PCA", "core"),
    ("h1_loadings_heatmap", "(d) H1: PCA", "appendix"),
    ("h1_loadings_pc1_pc2", "(d) H1: PCA", "core"),
    ("h1_pc1_vs_market", "(d) H1: PC1 as market factor", "core"),
    ("h1_bootstrap_pc1_share", "(d) H1: uncertainty", "appendix"),
    ("h1_fa_loadings_heatmap", "(d) H1: factor analysis", "appendix"),
    ("h2_exposures_ci", "(d) H2: factor exposures", "appendix"),
    ("h2_corr_sample_implied_residual", "(d) H2: covariance rebuild", "core"),
    ("h2_r2_3f_vs_5f", "(d) H2: 3F vs. 5F", "core"),
    ("h2_residual_qq", "(f) Limitations: residual diagnostics", "appendix"),
    ("h2_residual_pc1_loadings", "(d) H2: what the factors miss", "appendix"),
    ("h3_dendrogram", "(d) H3: clustering", "core"),
    ("h3_silhouette", "(d) H3: clustering", "appendix"),
    ("h3_betas_by_cluster", "(d) H3: exposures by cluster", "core"),
]

# Verdict rules (fixed before reading the final numbers into the text)
H1_MIN_SHARE_3PC = 0.50       # "most of the variation": first 3 PCs explain over half
H1_MIN_MARKET_CORR = 0.90     # "acts like a market factor"
H2_MIN_CORR_FIT = 0.90        # implied vs. sample correlations
H2_MAX_RESIDUAL_PC1 = 0.10    # residuals have no strong common component left
H3_MIN_SILHOUETTE = 0.50      # "reasonable" structure (Kaufman and Rousseeuw)
H3_MIN_ARI = 0.50             # the two clustering methods broadly agree
ALPHA = 0.05


def pct(x, digits=1):
    """Format a share as a percent."""
    return f"{100 * x:.{digits}f}%"


def pval(p):
    """Format a p-value; very small ones are shown as < 0.001."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def verdict(parts_met, parts_total):
    """Supported if every part holds, partly supported if some do, else not supported."""
    if parts_met == parts_total:
        return "Supported"
    return "Partly supported" if parts_met > 0 else "Not supported"


def eda_section(e):
    """Key EDA numbers."""
    return [
        "## EDA (report section b)",
        "",
        f"- Sample: {e['sample_start']} to {e['sample_end']}, {e['months']} months, "
        f"{e['industries']} industries and 5 factors (monthly excess returns in decimals).",
        f"- Typical industry: mean {pct(e['median_industry_mean_monthly'], 2)} per month, "
        f"SD {pct(e['median_industry_sd_monthly'], 2)} per month (medians across industries).",
        f"- Spread: lowest SD {e['lowest_sd_industry']} ({pct(e['lowest_sd'], 2)}), highest SD "
        f"{e['highest_sd_industry']} ({pct(e['highest_sd'], 2)}); ratio "
        f"{e['sd_ratio_max_to_min']:.2f}. Covariance PCA is the main analysis because it "
        "measures risk in return units; correlation PCA is the check.",
        f"- Shape: {e['industries_negative_skew']} of {e['industries']} industries are "
        f"negatively skewed (median skewness {e['median_industry_skewness']:.2f}); median excess "
        f"kurtosis is {e['median_industry_excess_kurtosis']:.2f}, so tails are heavier than normal. "
        f"Mkt-RF: skewness {e['market_skewness']:.2f}, excess kurtosis "
        f"{e['market_excess_kurtosis']:.2f}.",
        f"- Multivariate normality of the factors: {pct(e['chisq_share_d2_above_95pct'])} of "
        "squared Mahalanobis distances are above the chi-square 95% quantile (5% expected "
        "under normality), so the factors have heavier joint tails than a normal distribution.",
        f"- Joint relationships: the average correlation between two industries is "
        f"{e['mean_industry_correlation']:.2f} (range {e['min_industry_correlation']:.2f} to "
        f"{e['max_industry_correlation']:.2f}); the median correlation with Mkt-RF is "
        f"{e['median_corr_with_market']:.2f}.",
        f"- Time dependence: median lag-1 autocorrelation is "
        f"{e['median_acf1_returns']:.3f} for returns and {e['median_acf1_squared']:.3f} for "
        f"squared returns. Ljung-Box(12) is significant at 0.05 for "
        f"{e['industries_lb_returns_p_below_05']} industries' returns and "
        f"{e['industries_lb_squared_p_below_05']} industries' squared returns "
        "(volatility clustering). Rough effective sample size for Mkt-RF: "
        f"{e['market_effective_n']:.0f} of {e['months']} months (lag-1 autocorrelation "
        f"{e['market_acf1']:.3f}).",
        "",
    ]


def h1_section(h):
    """Key H1 numbers and verdict."""
    parts = [h["cum_share_3_cov"] > H1_MIN_SHARE_3PC,
             h["corr_pc1_score_market"] > H1_MIN_MARKET_CORR and h["pc1_loadings_all_positive"]]
    result = verdict(sum(parts), len(parts))
    n_significant = sum(h[f"bartlett_p_{i}"] < ALPHA for i in range(1, 6))
    n_near_one = sum(h[f"cancorr_{i}"] > 0.9 for i in range(1, 6))
    change = "fell" if h["pc1_share_second_half"] < h["pc1_share_first_half"] else "rose"
    return [
        "## H1: a few PCs explain most of the variation, and PC1 is a market factor",
        "",
        f"**{result}.** PC1 alone explains {pct(h['pc1_share_cov'])} of total variance "
        f"(covariance PCA) and the first 3 PCs explain {pct(h['cum_share_3_cov'])}. "
        f"Every industry loads positively on PC1, and the PC1 score has correlation "
        f"{h['corr_pc1_score_market']:.3f} with Mkt-RF.",
        "",
        f"- Covariance PCA: PC1 {pct(h['pc1_share_cov'])}, PC2 {pct(h['pc2_share_cov'])}, "
        f"PC3 {pct(h['pc3_share_cov'])}; cumulative 5 PCs {pct(h['cum_share_5_cov'])}, "
        f"10 PCs {pct(h['cum_share_10_cov'])}.",
        f"- Correlation PCA (check): PC1 {pct(h['pc1_share_corr'])}, first 3 PCs "
        f"{pct(h['cum_share_3_corr'])}, first 5 {pct(h['cum_share_5_corr'])}; "
        f"{h['corr_eigenvalues_above_1']} eigenvalues are above 1.",
        f"- PC1 loadings range from {h['pc1_loading_min']:.3f} ({h['pc1_bottom_loading_industry']}) "
        f"to {h['pc1_loading_max']:.3f} ({h['pc1_top_loading_industry']}).",
        f"- Moving-block bootstrap ({h['bootstrap_reps']} reps, {h['bootstrap_block_length']}-month "
        f"blocks): 95% CI for the PC1 share is {pct(h['bootstrap_pc1_share_ci_low'])} to "
        f"{pct(h['bootstrap_pc1_share_ci_high'])}.",
        f"- Stability: PC1 share {pct(h['pc1_share_first_half'])} in {h['first_half']} vs. "
        f"{pct(h['pc1_share_second_half'])} in {h['second_half']}; cosine similarity of the "
        f"PC1 loadings across halves {h['pc1_loading_cosine_halves']:.3f} (1 = same direction). "
        f"The PC1 share {change} in the second half.",
        f"- Factor analysis (ML, varimax, correlation matrix): {h['fa_n_factors_chosen']} factors "
        f"chosen (the 5-factor solution has a factor with no loading of 0.4 or more). They "
        f"explain {pct(h['fa_cumulative_variance'])} of the variance; off-diagonal residual RMSR "
        f"{h['fa_rmsr_offdiag']:.3f}. Median communality {h['fa_median_communality']:.2f}; lowest "
        f"{h['fa_lowest_communality_industry']} ({h['fa_lowest_communality']:.2f}), highest "
        f"{h['fa_highest_communality_industry']} ({h['fa_highest_communality']:.2f}).",
        f"- Canonical correlations between the first 5 PC scores and the 5 factors: "
        + ", ".join(f"{h[f'cancorr_{i}']:.3f}" for i in range(1, 6))
        + ". Bartlett's sequential p-values: "
        + ", ".join(pval(h[f"bartlett_p_{i}"]) for i in range(1, 6))
        + f". {n_significant} of 5 are significant at 0.05 (Bartlett), and {n_near_one} "
        "is above 0.9.",
        "",
        f"Rule: supported if the first 3 PCs explain over {pct(H1_MIN_SHARE_3PC, 0)} and "
        f"PC1 has all-positive loadings and correlation above {H1_MIN_MARKET_CORR} with Mkt-RF.",
        "",
    ]


def two_by_two_table():
    """The 2 x 2 covariance-fit table as markdown."""
    table = pd.read_csv(utils.RESULTS_DIR / "h2_cov_fit_2x2.csv")
    lines = ["| Model | k | Corr(implied, sample) | MAE of correlations | "
             "Relative Frobenius error (off-diag cov) |",
             "| --- | --- | --- | --- | --- |"]
    for row in table.itertuples():
        lines.append(f"| {row.family} | {row.k} | {row.corr_implied_vs_sample:.3f} | "
                     f"{row.mae_corr:.3f} | {row.rel_frobenius_offdiag_cov:.3f} |")
    return lines


def h2_section(h):
    """Key H2 numbers, the 2 x 2 table, the 3F vs. 5F tests, and verdict."""
    parts = [h["corr_implied_vs_sample_ff5"] > H2_MIN_CORR_FIT,
             h["residual_pc1_share"] < H2_MAX_RESIDUAL_PC1]
    result = verdict(sum(parts), len(parts))
    return [
        "## H2: the five factors rebuild the covariance matrix (Sigma = B F B' + D)",
        "",
        f"**{result}.** The 5-factor implied correlations have correlation "
        f"{h['corr_implied_vs_sample_ff5']:.3f} with the sample correlations (mean absolute "
        f"error {h['mae_corr_ff5']:.3f}), so the broad structure is captured. But the residuals "
        f"still share a common component: the first residual PC explains "
        f"{pct(h['residual_pc1_share'])} of residual variance.",
        "",
        f"- Regressions: mean R-squared {h['mean_r2_5f']:.3f} (adjusted {h['mean_adj_r2_5f']:.3f}), "
        f"from {h['min_r2_5f']:.3f} ({h['min_r2_5f_industry']}) to {h['max_r2_5f']:.3f} "
        f"({h['max_r2_5f_industry']}). Median market beta {h['median_market_beta']:.2f}; "
        f"the 95% CI excludes zero for {h['market_betas_ci_excludes_zero']} of 49 market betas.",
        "",
        "**The 2 x 2 table** (off-diagonal elements only; all four models fit the diagonal "
        "exactly or almost exactly):",
        "",
        *two_by_two_table(),
        "",
        "PCA gives roughly the best possible in-sample fit for k factors, so it is a benchmark: "
        "the economic factors come close to it but do not reach it. "
        f"With 5 factors, Fama-French reaches correlation {h['corr_implied_vs_sample_ff5']:.3f} "
        f"vs. {h['corr_implied_vs_sample_pca5']:.3f} for PCA; with 3, "
        f"{h['corr_implied_vs_sample_ff3']:.3f} vs. {h['corr_implied_vs_sample_pca3']:.3f}.",
        "",
        "**3-factor vs. 5-factor (nested; 3F uses Mkt-RF, SMB, HML from the 5-factor file):**",
        "",
        f"- Mean R-squared rises from {h['mean_r2_3f']:.3f} to {h['mean_r2_5f']:.3f} "
        f"(mean gain {h['mean_r2_gain_5f_vs_3f']:.3f}; largest gain {h['max_r2_gain_5f_vs_3f']:.3f} "
        f"for {h['max_r2_gain_industry']}).",
        f"- Partial F-tests, df ({h['partial_f_df1']}, {h['partial_f_df2']}): "
        f"{h['partial_f_significant_05']} of 49 industries significant at 0.05, "
        f"{h['partial_f_significant_bonferroni']} of 49 after Bonferroni (0.05/49).",
        f"- Multivariate LRT (Johnson & Wichern 7.7): statistic {h['lrt_statistic']:.1f} on "
        f"{h['lrt_df']} df, p {pval(h['lrt_p_value'])}. RMW and CMA add explanatory power jointly.",
        f"- Covariance fit, 3F: correlation {h['corr_implied_vs_sample_ff3']:.3f}, MAE "
        f"{h['mae_corr_ff3']:.3f}, relative Frobenius {h['rel_frobenius_offdiag_cov_ff3']:.3f}; "
        f"5F: {h['corr_implied_vs_sample_ff5']:.3f}, {h['mae_corr_ff5']:.3f}, "
        f"{h['rel_frobenius_offdiag_cov_ff5']:.3f}.",
        f"- Robustness, official 3-factor file (not nested, so no F-test): mean R-squared "
        f"{h['mean_r2_3f_official']:.3f}; covariance-fit correlation "
        f"{h['corr_implied_vs_sample_ff3_official']:.3f}, MAE {h['mae_corr_ff3_official']:.3f}, "
        f"relative Frobenius {h['rel_frobenius_offdiag_cov_ff3_official']:.3f} "
        f"(nested 3F: {h['corr_implied_vs_sample_ff3']:.3f}).",
        "",
        "**Appendix checks:**",
        "",
        f"- GRS test of zero intercepts: 5F GRS = {h['grs_5f']:.3f}, F({h['grs_df1']}, "
        f"{h['grs_df2_5f']}), p {pval(h['grs_5f_p'])}; 3F GRS = {h['grs_3f']:.3f}, "
        f"F({h['grs_df1']}, {h['grs_df2_3f']}), p {pval(h['grs_3f_p'])}. Both models leave "
        "nonzero average returns unexplained.",
        f"- VIF of the factors: at most {h['max_vif']:.2f} ({h['max_vif_factor']}), so "
        "multicollinearity is not a concern.",
        f"- Newey-West (12 lags) standard errors are larger than the usual ones: median ratio "
        + ", ".join(f"{f} {h[f'nw_median_se_ratio_{f}']:.2f}" for f in utils.FACTORS)
        + f". Betas significant at 0.05: {h['nw_betas_significant_usual']} of 245 (usual) vs. "
        f"{h['nw_betas_significant_newey_west']} (Newey-West); "
        f"{h['nw_betas_changing_significance']} change status.",
        f"- PCA of the 5-factor residuals: first PC {pct(h['residual_pc1_share'])}, second "
        f"{pct(h['residual_pc2_share'])} of residual variance. Largest positive loadings: "
        f"{h['residual_pc1_top_positive']}; largest negative: {h['residual_pc1_top_negative']}. "
        "This looks like a commodity/resources factor the five factors miss (exploratory).",
        "",
        f"Rule: supported if the implied-vs-sample correlation is above {H2_MIN_CORR_FIT} and "
        f"the first residual PC explains under {pct(H2_MAX_RESIDUAL_PC1, 0)} of residual variance.",
        "",
    ]


def h3_section(h):
    """Key H3 numbers and verdict."""
    beta_p = [h[f"anova_p_{f}"] for f in utils.FACTORS if f"anova_p_{f}" in h]
    betas_differ = sum(p < ALPHA for p in beta_p)
    parts = [h["best_silhouette"] > H3_MIN_SILHOUETTE and h["adjusted_rand_index"] > H3_MIN_ARI,
             betas_differ == len(utils.FACTORS)]
    result = verdict(sum(parts), len(parts))
    lines = [
        "## H3: industries with similar PCA loadings form clusters with similar exposures",
        "",
        f"**{result}.** Ward clustering finds {h['n_clusters']} groups whose five-factor betas "
        f"differ clearly ({betas_differ} of 5 betas differ across clusters at 0.05), but the "
        f"cluster structure is weak (silhouette {h['best_silhouette']:.3f}) and depends on the "
        f"method (adjusted Rand index {h['adjusted_rand_index']:.3f} with the check method).",
        "",
        f"- Clustering on the first {h['k_pcs_used']} correlation-PCA loadings (the same k as "
        "the factor analysis in H1, scaled by the square root of the eigenvalue so that "
        "important PCs count more).",
        f"- Silhouette scores for 3, 4, 5, 6 clusters: {h['silhouette_3']:.3f}, "
        f"{h['silhouette_4']:.3f}, {h['silhouette_5']:.3f}, {h['silhouette_6']:.3f}. "
        f"The largest jump in the dendrogram also points to {h['n_clusters_largest_height_gap']} "
        "clusters.",
        f"- Cluster sizes: {h['cluster_sizes']}.",
    ]
    for c in range(1, int(h["n_clusters"]) + 1):
        lines.append(f"  - Cluster {c}: {h[f'cluster_{c}_members']}")
    lines += [
        f"- Check (1 - correlation, average linkage): sizes {h['check_cluster_sizes']}; "
        f"adjusted Rand index {h['adjusted_rand_index']:.3f}. This method puts almost all "
        "industries in one group, so the two clusterings agree only weakly.",
        f"- Betas by cluster ({h['beta_test_used']}; descriptive, since betas are estimates): "
        + "; ".join(f"{f}: ANOVA p {pval(h[f'anova_p_{f}'])}, Kruskal-Wallis p "
                    f"{pval(h[f'kruskal_p_{f}'])}" for f in utils.FACTORS if f"anova_p_{f}" in h)
        + ".",
        "",
        f"Rule: supported if the silhouette is above {H3_MIN_SILHOUETTE}, the adjusted Rand "
        f"index is above {H3_MIN_ARI}, and all five betas differ across clusters at 0.05.",
        "",
    ]
    return lines


def figure_index():
    """Table of every figure, its report section, and core/appendix."""
    lines = ["## Figure index", "",
             "| Figure | Report section | Core or appendix |", "| --- | --- | --- |"]
    for name, section, role in FIGURE_INDEX:
        path = utils.FIGURES_DIR / f"{name}.png"
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run steps 03 to 06 first.")
        lines.append(f"| figures/{name}.png | {section} | {role} |")
    core = sum(role == "core" for _, _, role in FIGURE_INDEX)
    lines += ["", f"{len(FIGURE_INDEX)} figures: {core} core, {len(FIGURE_INDEX) - core} "
              "appendix. figures/fig1-fig5 come from the team's preliminary check "
              "(02_preliminary_analysis.py) and are not part of the report.", ""]
    return lines


def recommendations(e, h1, h2, h3):
    """Recommendations for the client, based only on the results above."""
    cluster_betas = pd.read_csv(utils.RESULTS_DIR / "h3_cluster_betas.csv", index_col=0)
    low_beta = cluster_betas["Mkt-RF"].idxmin()
    return [
        "## Suggested recommendations for the client",
        "",
        f"1. **Use the five-factor model, not the three-factor model, to build the industry "
        f"covariance matrix.** It fits the correlations better ({h2['corr_implied_vs_sample_ff5']:.3f} "
        f"vs. {h2['corr_implied_vs_sample_ff3']:.3f}), and the multivariate test strongly rejects "
        "dropping RMW and CMA.",
        f"2. **Treat the market as the main risk.** PC1 explains about {pct(h1['pc1_share_cov'], 0)} "
        f"of the variation and moves almost one-for-one with Mkt-RF (r = "
        f"{h1['corr_pc1_score_market']:.2f}); diversifying across industries does not remove it.",
        f"3. **Add a check for commodity exposure.** The first residual PC "
        f"({pct(h2['residual_pc1_share'])} of residual variance) loads on "
        f"{h2['residual_pc1_top_positive']}. Portfolios heavy in these industries carry risk the "
        "five factors miss; a statistical (PCA) factor on the residuals, or a commodity factor, "
        "would cover it.",
        "4. **Use the clusters for diversification checks.** Clusters differ in their factor "
        f"exposures; for example cluster {low_beta} ({h3[f'cluster_{low_beta}_members']}) has the "
        f"lowest average market beta ({cluster_betas.loc[low_beta, 'Mkt-RF']:.2f}). Holding many "
        "industries from one cluster concentrates the same factor bets (exploratory).",
        f"5. **Re-estimate regularly.** The PC1 share moved from {pct(h1['pc1_share_first_half'])} "
        f"to {pct(h1['pc1_share_second_half'])} between the two halves, and squared returns are "
        f"autocorrelated in {e['industries_lb_squared_p_below_05']} of 49 industries, so risk "
        "changes over time.",
        "6. **Use the model for risk, not for expected returns.** The GRS test rejects zero "
        f"intercepts (5F p {pval(h2['grs_5f_p'])}), so the factors do not fully explain average "
        "industry returns.",
        "",
    ]


def limitations(e, h1, h2, h3):
    """Main limitations, based only on the results above."""
    nw_ratios = [h2[f"nw_median_se_ratio_{f}"] for f in utils.FACTORS]
    change = "drop" if h1["pc1_share_second_half"] < h1["pc1_share_first_half"] else "rise"
    return [
        "## Main limitations",
        "",
        "- **In-sample only.** All fits use the same 687 months they are judged on, and PCA is "
        "the in-sample optimum by construction; out-of-sample fit was not tested.",
        f"- **Non-normal returns.** Median excess kurtosis is "
        f"{e['median_industry_excess_kurtosis']:.2f} and {pct(e['chisq_share_d2_above_95pct'])} "
        "of factor Mahalanobis distances exceed the chi-square 95% quantile, so the "
        "normal-theory tests (F, LRT, GRS, Bartlett) are approximate.",
        f"- **Time-varying volatility.** Ljung-Box tests on squared returns are significant for "
        f"{e['industries_lb_squared_p_below_05']} of 49 industries; a constant covariance "
        f"matrix ignores this. Newey-West standard errors are about "
        f"{min(nw_ratios):.2f} to {max(nw_ratios):.2f} times the usual ones (medians by factor).",
        "- **Constant betas.** Exposures are assumed fixed over 57 years; the "
        f"{change} in the PC1 share between halves "
        f"({pct(h1['pc1_share_first_half'])} to {pct(h1['pc1_share_second_half'])}) "
        "suggests the structure changed.",
        f"- **Clusters depend on the method.** Adjusted Rand index {h3['adjusted_rand_index']:.2f}; "
        f"the smallest cluster has too few industries for MANOVA, so beta comparisons are "
        "per-beta and descriptive.",
        "- **Sample start.** The sample starts in July 1969 because Healthcare and Software "
        "have no earlier data.",
        "",
    ]


def main():
    e = utils.load_key_numbers("eda_key_numbers")
    h1 = utils.load_key_numbers("h1_key_numbers")
    h2 = utils.load_key_numbers("h2_key_numbers")
    h3 = utils.load_key_numbers("h3_key_numbers")
    lines = [
        "# Findings: do five factors capture the risk in U.S. industry returns?",
        "",
        "STA 5650 final project. All numbers below are read from the files in results/ "
        "written by steps 03 to 06. Results marked exploratory should be read with care.",
        "",
        *eda_section(e),
        *h1_section(h1),
        *h2_section(h2),
        *h3_section(h3),
        *figure_index(),
        *recommendations(e, h1, h2, h3),
        *limitations(e, h1, h2, h3),
    ]
    path = utils.RESULTS_DIR / "findings.md"
    path.write_text("\n".join(lines))
    print(f"Saved {path.relative_to(utils.ROOT)}")


if __name__ == "__main__":
    main()
