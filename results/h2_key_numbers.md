# H2 key numbers (factor models)

| Key | Value |
| --- | --- |
| mean_r2_5f | 0.6 |
| median_r2_5f | 0.63 |
| min_r2_5f | 0.0776 |
| min_r2_5f_industry | Gold |
| max_r2_5f | 0.8723 |
| max_r2_5f_industry | BusSv |
| mean_adj_r2_5f | 0.5971 |
| mean_r2_3f | 0.576 |
| mean_r2_3f_official | 0.5743 |
| mean_r2_gain_5f_vs_3f | 0.024 |
| max_r2_gain_5f_vs_3f | 0.08329 |
| max_r2_gain_industry | Hshld |
| median_market_beta | 1.08 |
| market_betas_ci_excludes_zero | 49 |
| corr_implied_vs_sample_ff5 | 0.9444 |
| mae_corr_ff5 | 0.03706 |
| rel_frobenius_offdiag_cov_ff5 | 0.09685 |
| corr_implied_vs_sample_ff3 | 0.9163 |
| mae_corr_ff3 | 0.04778 |
| rel_frobenius_offdiag_cov_ff3 | 0.1121 |
| corr_implied_vs_sample_ff3_official | 0.9158 |
| mae_corr_ff3_official | 0.0488 |
| rel_frobenius_offdiag_cov_ff3_official | 0.114 |
| corr_implied_vs_sample_pca5 | 0.9772 |
| mae_corr_pca5 | 0.02319 |
| rel_frobenius_offdiag_cov_pca5 | 0.05437 |
| corr_implied_vs_sample_pca3 | 0.9499 |
| mae_corr_pca3 | 0.03264 |
| rel_frobenius_offdiag_cov_pca3 | 0.08365 |
| partial_f_df1 | 2 |
| partial_f_df2 | 681 |
| partial_f_significant_05 | 44 |
| partial_f_significant_bonferroni | 37 |
| bonferroni_level | 0.00102 |
| lrt_statistic | 680.9 |
| lrt_df | 98 |
| lrt_p_value | 4.591e-88 |
| log_wilks_lambda | -1.036 |
| grs_5f | 2.295 |
| grs_5f_p | 3.089e-06 |
| grs_3f | 1.791 |
| grs_3f_p | 0.001033 |
| grs_df1 | 49 |
| grs_df2_5f | 633 |
| grs_df2_3f | 635 |
| max_vif | 2.098 |
| max_vif_factor | CMA |
| nw_median_se_ratio_Mkt-RF | 1.323 |
| nw_median_se_ratio_SMB | 1.423 |
| nw_median_se_ratio_HML | 1.374 |
| nw_median_se_ratio_RMW | 1.553 |
| nw_median_se_ratio_CMA | 1.317 |
| nw_betas_significant_usual | 181 |
| nw_betas_significant_newey_west | 163 |
| nw_betas_changing_significance | 18 |
| residual_pc1_share | 0.1485 |
| residual_pc2_share | 0.08888 |
| residual_pc1_top_positive | Gold, Coal, Mines, Steel |
| residual_pc1_top_negative | Rtail, Banks, Clths, Txtls |

Notes:

- Covariance-fit metrics use off-diagonal elements only.
- corr_implied_vs_sample: correlation between implied and sample correlations (1 is perfect). mae_corr: mean absolute error of the implied correlations. rel_frobenius_offdiag_cov: ||offdiag(Sigma_hat - S)|| / ||offdiag(S)||.
- PCA models match the diagonal of S exactly. Fama-French models match it up to 0.68% (D uses df n - r - 1, S uses n - 1).
- The official 3-factor file is not nested in the 5-factor model, so no partial F-test is run on it.
