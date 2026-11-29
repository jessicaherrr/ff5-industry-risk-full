# Findings: do five factors capture the risk in U.S. industry returns?

STA 5650 final project. All numbers below are read from the files in results/ written by steps 03 to 06. Results marked exploratory should be read with care.

## EDA (report section b)

- Sample: 1969-07 to 2026-09, 687 months, 49 industries and 5 factors (monthly excess returns in decimals).
- Typical industry: mean 0.66% per month, SD 6.48% per month (medians across industries).
- Spread: lowest SD Util (4.14%), highest SD Coal (11.25%); ratio 2.71. Covariance PCA is the main analysis because it measures risk in return units; correlation PCA is the check.
- Shape: 36 of 49 industries are negatively skewed (median skewness -0.15); median excess kurtosis is 1.93, so tails are heavier than normal. Mkt-RF: skewness -0.50, excess kurtosis 1.65.
- Multivariate normality of the factors: 9.2% of squared Mahalanobis distances are above the chi-square 95% quantile (5% expected under normality), so the factors have heavier joint tails than a normal distribution.
- Joint relationships: the average correlation between two industries is 0.56 (range 0.09 to 0.86); the median correlation with Mkt-RF is 0.75.
- Time dependence: median lag-1 autocorrelation is 0.048 for returns and 0.128 for squared returns. Ljung-Box(12) is significant at 0.05 for 10 industries' returns and 47 industries' squared returns (volatility clustering). Rough effective sample size for Mkt-RF: 636 of 687 months (lag-1 autocorrelation 0.038).

## H1: a few PCs explain most of the variation, and PC1 is a market factor

**Supported.** PC1 alone explains 55.0% of total variance (covariance PCA) and the first 3 PCs explain 65.4%. Every industry loads positively on PC1, and the PC1 score has correlation 0.955 with Mkt-RF.

- Covariance PCA: PC1 55.0%, PC2 6.4%, PC3 4.0%; cumulative 5 PCs 72.2%, 10 PCs 80.5%.
- Correlation PCA (check): PC1 57.8%, first 3 PCs 66.1%, first 5 70.9%; 5 eigenvalues are above 1.
- PC1 loadings range from 0.066 (Util) to 0.197 (Softw).
- Moving-block bootstrap (1000 reps, 12-month blocks): 95% CI for the PC1 share is 50.5% to 59.9%.
- Stability: PC1 share 62.9% in 1969-07 to 1998-01 vs. 50.5% in 1998-02 to 2026-09; cosine similarity of the PC1 loadings across halves 0.956 (1 = same direction). The PC1 share fell in the second half.
- Factor analysis (ML, varimax, correlation matrix): 4 factors chosen (the 5-factor solution has a factor with no loading of 0.4 or more). They explain 65.7% of the variance; off-diagonal residual RMSR 0.027. Median communality 0.68; lowest Gold (0.19), highest Mach (0.89).
- Canonical correlations between the first 5 PC scores and the 5 factors: 0.980, 0.687, 0.412, 0.134, 0.059. Bartlett's sequential p-values: < 0.001, < 0.001, < 0.001, 0.005, 0.124. 4 of 5 are significant at 0.05 (Bartlett), and 1 is above 0.9.

Rule: supported if the first 3 PCs explain over 50% and PC1 has all-positive loadings and correlation above 0.9 with Mkt-RF.

## H2: the five factors rebuild the covariance matrix (Sigma = B F B' + D)

**Partly supported.** The 5-factor implied correlations have correlation 0.944 with the sample correlations (mean absolute error 0.037), so the broad structure is captured. But the residuals still share a common component: the first residual PC explains 14.9% of residual variance.

- Regressions: mean R-squared 0.600 (adjusted 0.597), from 0.078 (Gold) to 0.872 (BusSv). Median market beta 1.08; the 95% CI excludes zero for 49 of 49 market betas.

**The 2 x 2 table** (off-diagonal elements only; all four models fit the diagonal exactly or almost exactly):

| Model | k | Corr(implied, sample) | MAE of correlations | Relative Frobenius error (off-diag cov) |
| --- | --- | --- | --- | --- |
| PCA | 3 | 0.950 | 0.033 | 0.084 |
| PCA | 5 | 0.977 | 0.023 | 0.054 |
| Fama-French | 3 | 0.916 | 0.048 | 0.112 |
| Fama-French | 5 | 0.944 | 0.037 | 0.097 |

PCA gives roughly the best possible in-sample fit for k factors, so it is a benchmark: the economic factors come close to it but do not reach it. With 5 factors, Fama-French reaches correlation 0.944 vs. 0.977 for PCA; with 3, 0.916 vs. 0.950.

**3-factor vs. 5-factor (nested; 3F uses Mkt-RF, SMB, HML from the 5-factor file):**

- Mean R-squared rises from 0.576 to 0.600 (mean gain 0.024; largest gain 0.083 for Hshld).
- Partial F-tests, df (2, 681): 44 of 49 industries significant at 0.05, 37 of 49 after Bonferroni (0.05/49).
- Multivariate LRT (Johnson & Wichern 7.7): statistic 680.9 on 98 df, p < 0.001. RMW and CMA add explanatory power jointly.
- Covariance fit, 3F: correlation 0.916, MAE 0.048, relative Frobenius 0.112; 5F: 0.944, 0.037, 0.097.
- Robustness, official 3-factor file (not nested, so no F-test): mean R-squared 0.574; covariance-fit correlation 0.916, MAE 0.049, relative Frobenius 0.114 (nested 3F: 0.916).

**Appendix checks:**

- GRS test of zero intercepts: 5F GRS = 2.295, F(49, 633), p < 0.001; 3F GRS = 1.791, F(49, 635), p 0.001. Both models leave nonzero average returns unexplained.
- VIF of the factors: at most 2.10 (CMA), so multicollinearity is not a concern.
- Newey-West (12 lags) standard errors are larger than the usual ones: median ratio Mkt-RF 1.32, SMB 1.42, HML 1.37, RMW 1.55, CMA 1.32. Betas significant at 0.05: 181 of 245 (usual) vs. 163 (Newey-West); 18 change status.
- PCA of the 5-factor residuals: first PC 14.9%, second 8.9% of residual variance. Largest positive loadings: Gold, Coal, Mines, Steel; largest negative: Rtail, Banks, Clths, Txtls. This looks like a commodity/resources factor the five factors miss (exploratory).

Rule: supported if the implied-vs-sample correlation is above 0.9 and the first residual PC explains under 10% of residual variance.

## H3: industries with similar PCA loadings form clusters with similar exposures

**Partly supported.** Ward clustering finds 4 groups whose five-factor betas differ clearly (5 of 5 betas differ across clusters at 0.05), but the cluster structure is weak (silhouette 0.408) and depends on the method (adjusted Rand index 0.213 with the check method).

- Clustering on the first 4 correlation-PCA loadings (the same k as the factor analysis in H1, scaled by the square root of the eigenvalue so that important PCs count more).
- Silhouette scores for 3, 4, 5, 6 clusters: 0.364, 0.408, 0.357, 0.256. The largest jump in the dendrogram also points to 4 clusters.
- Cluster sizes: 8/7/4/30.
  - Cluster 1: Food, Soda, Beer, Smoke, Hshld, MedEq, Drugs, Util
  - Cluster 2: Steel, FabPr, Mach, Gold, Mines, Coal, Oil
  - Cluster 3: Hardw, Softw, Chips, LabEq
  - Cluster 4: Agric, Toys, Fun, Books, Clths, Hlth, Chems, Rubbr, Txtls, BldMt, Cnstr, ElcEq, Autos, Aero, Ships, Guns, Telcm, PerSv, BusSv, Paper, Boxes, Trans, Whlsl, Rtail, Meals, Banks, Insur, RlEst, Fin, Other
- Check (1 - correlation, average linkage): sizes 2/44/2/1; adjusted Rand index 0.213. This method puts almost all industries in one group, so the two clusterings agree only weakly.
- Betas by cluster (per-beta ANOVA and Kruskal-Wallis; descriptive, since betas are estimates): Mkt-RF: ANOVA p < 0.001, Kruskal-Wallis p < 0.001; SMB: ANOVA p 0.004, Kruskal-Wallis p 0.003; HML: ANOVA p < 0.001, Kruskal-Wallis p < 0.001; RMW: ANOVA p < 0.001, Kruskal-Wallis p < 0.001; CMA: ANOVA p < 0.001, Kruskal-Wallis p < 0.001.

Rule: supported if the silhouette is above 0.5, the adjusted Rand index is above 0.5, and all five betas differ across clusters at 0.05.

## Figure index

| Figure | Report section | Core or appendix |
| --- | --- | --- |
| figures/eda_boxplots_industries.png | (b) EDA: distributions | core |
| figures/eda_histograms.png | (b) EDA: distributions | core |
| figures/eda_qq_plots.png | (b) EDA: normality | appendix |
| figures/eda_chisq_plot_factors.png | (b) EDA: multivariate normality | appendix |
| figures/eda_corr_heatmap_industries.png | (b) EDA: joint relationships | core |
| figures/eda_corr_heatmap_factors.png | (b) EDA: joint relationships | core |
| figures/eda_scatter_vs_market.png | (b) EDA: joint relationships | appendix |
| figures/h1_scree_plot.png | (d) H1: PCA | core |
| figures/h1_loadings_heatmap.png | (d) H1: PCA | appendix |
| figures/h1_loadings_pc1_pc2.png | (d) H1: PCA | core |
| figures/h1_pc1_vs_market.png | (d) H1: PC1 as market factor | core |
| figures/h1_bootstrap_pc1_share.png | (d) H1: uncertainty | appendix |
| figures/h1_fa_loadings_heatmap.png | (d) H1: factor analysis | appendix |
| figures/h2_exposures_ci.png | (d) H2: factor exposures | appendix |
| figures/h2_corr_sample_implied_residual.png | (d) H2: covariance rebuild | core |
| figures/h2_r2_3f_vs_5f.png | (d) H2: 3F vs. 5F | core |
| figures/h2_residual_qq.png | (f) Limitations: residual diagnostics | appendix |
| figures/h2_residual_pc1_loadings.png | (d) H2: what the factors miss | appendix |
| figures/h3_dendrogram.png | (d) H3: clustering | core |
| figures/h3_silhouette.png | (d) H3: clustering | appendix |
| figures/h3_betas_by_cluster.png | (d) H3: exposures by cluster | core |

21 figures: 11 core, 10 appendix. figures/fig1-fig5 come from the team's preliminary check (02_preliminary_analysis.py) and are not part of the report.

## Suggested recommendations for the client

1. **Use the five-factor model, not the three-factor model, to build the industry covariance matrix.** It fits the correlations better (0.944 vs. 0.916), and the multivariate test strongly rejects dropping RMW and CMA.
2. **Treat the market as the main risk.** PC1 explains about 55% of the variation and moves almost one-for-one with Mkt-RF (r = 0.95); diversifying across industries does not remove it.
3. **Add a check for commodity exposure.** The first residual PC (14.9% of residual variance) loads on Gold, Coal, Mines, Steel. Portfolios heavy in these industries carry risk the five factors miss; a statistical (PCA) factor on the residuals, or a commodity factor, would cover it.
4. **Use the clusters for diversification checks.** Clusters differ in their factor exposures; for example cluster 1 (Food, Soda, Beer, Smoke, Hshld, MedEq, Drugs, Util) has the lowest average market beta (0.81). Holding many industries from one cluster concentrates the same factor bets (exploratory).
5. **Re-estimate regularly.** The PC1 share moved from 62.9% to 50.5% between the two halves, and squared returns are autocorrelated in 47 of 49 industries, so risk changes over time.
6. **Use the model for risk, not for expected returns.** The GRS test rejects zero intercepts (5F p < 0.001), so the factors do not fully explain average industry returns.

## Main limitations

- **In-sample only.** All fits use the same 687 months they are judged on, and PCA is the in-sample optimum by construction; out-of-sample fit was not tested.
- **Non-normal returns.** Median excess kurtosis is 1.93 and 9.2% of factor Mahalanobis distances exceed the chi-square 95% quantile, so the normal-theory tests (F, LRT, GRS, Bartlett) are approximate.
- **Time-varying volatility.** Ljung-Box tests on squared returns are significant for 47 of 49 industries; a constant covariance matrix ignores this. Newey-West standard errors are about 1.32 to 1.55 times the usual ones (medians by factor).
- **Constant betas.** Exposures are assumed fixed over 57 years; the drop in the PC1 share between halves (62.9% to 50.5%) suggests the structure changed.
- **Clusters depend on the method.** Adjusted Rand index 0.21; the smallest cluster has too few industries for MANOVA, so beta comparisons are per-beta and descriptive.
- **Sample start.** The sample starts in July 1969 because Healthcare and Software have no earlier data.
